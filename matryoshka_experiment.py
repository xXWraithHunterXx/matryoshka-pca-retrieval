"""Run Nomic prefix versus PCA retrieval on official BEIR test collections."""
import argparse
import csv
import json
import math
import platform
import time
import urllib.request
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
MODEL = "nomic-ai/nomic-embed-text-v1.5"
DIMS = (64, 128, 256, 512)


def download(url, path):
    if not path.exists():
        temp = path.with_suffix(".partial")
        urllib.request.urlretrieve(url, temp)
        temp.replace(path)
    return path


def loadCollection(name, assets):
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    with zipfile.ZipFile(download(url, assets / f"{name}.zip")) as archive:
        def readJsonl(file):
            return {record["_id"]: record for record in map(json.loads, archive.open(f"{name}/{file}"))}

        corpus = readJsonl("corpus.jsonl")
        queries = readJsonl("queries.jsonl")
        qrels = {}
        for line in archive.read(f"{name}/qrels/test.tsv").decode().splitlines()[1:]:
            query, doc, grade = line.split("\t")
            if int(grade) > 0:
                qrels.setdefault(query, {})[doc] = int(grade)
    assert all(query in queries and set(grades) <= corpus.keys() for query, grades in qrels.items())
    return corpus, queries, qrels


def encoder(assets, threads, maxTokens, modelFile="model.onnx"):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
    tokenizer = Tokenizer.from_file(str(download(f"{base}/tokenizer.json", assets / "tokenizer.json")))
    tokenizer.enable_truncation(max_length=maxTokens)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(download(f"{base}/onnx/{modelFile}?download=true", assets / modelFile)),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inputs = {item.name for item in session.get_inputs()}

    def encode(texts, label):
        vectors = np.empty((len(texts), 768), dtype=np.float32)
        start = time.perf_counter()
        # Group similar lengths to cut padding.
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        for offset in range(0, len(texts), 16):
            indices = order[offset:offset + 16]
            tokens = tokenizer.encode_batch([texts[idx] for idx in indices])
            mask = np.array([x.attention_mask for x in tokens], dtype=np.int64)
            batch = {
                "input_ids": np.array([x.ids for x in tokens], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.array([x.type_ids for x in tokens], dtype=np.int64),
            }
            hidden = session.run(None, {key: batch[key] for key in inputs})[0]
            assert hidden.ndim == 3 and hidden.shape[-1] == 768
            pooled = (hidden * mask[..., None].astype(np.float32)).sum(1) / mask.sum(1, keepdims=True)
            centered = pooled - pooled.mean(1, keepdims=True)
            vectors[indices] = centered / np.sqrt((centered ** 2).mean(1, keepdims=True) + 1e-5)
            if offset % 1024 == 0:
                print(f"{label}: {offset + len(indices)}/{len(texts)}", flush=True)
        return vectors, time.perf_counter() - start

    return encode


def normalize(vectors):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def topIndices(docs, query):
    # Break ties by document order.
    return np.argsort(-(docs @ query), kind="stable")[:100]


def metrics(ranking, grades):
    hits = [grades.get(doc, 0) for doc in ranking]
    def dcg(values):
        return sum(value / math.log2(i + 2) for i, value in enumerate(values[:10]))

    return {
        "ndcg10": dcg(hits) / dcg(sorted(grades.values(), reverse=True)),
        "recall10": sum(x > 0 for x in hits[:10]) / len(grades),
        "recall100": sum(x > 0 for x in hits[:100]) / len(grades),
        "mrr10": next((1 / (i + 1) for i, x in enumerate(hits[:10]) if x > 0), 0),
    }


def evaluate(name, method, dim, docs, queries, docIds, queryIds, qrels):
    rankings = [topIndices(docs, q) for q in queries]
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        for query in queries:
            topIndices(docs, query)
        elapsed.append(time.perf_counter() - start)
    median = float(np.median(elapsed))
    details = []
    for qid, indexes in zip(queryIds, rankings):
        ranking = [docIds[i] for i in indexes]
        details.append({"dataset": name, "method": method, "dimension": dim, "query_id": qid,
                        **metrics(ranking, qrels[qid]), "top10": "|".join(ranking[:10])})
    summary = {
        "dataset": name, "method": method, "dimension": dim, "documents": len(docs),
        "queries": len(queries), "vector_mib": docs.nbytes / 2**20,
        "search_ms_per_query": median * 1000 / len(queries), "search_queries_per_s": len(queries) / median,
        **{key: float(np.mean([row[key] for row in details])) for key in ("ndcg10", "recall10", "recall100", "mrr10")},
    }
    return summary, details


def writeCsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", choices=["scifact", "nfcorpus"], default=["scifact", "nfcorpus"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--encoder-file", choices=["model.onnx", "model_int8.onnx"], default="model.onnx")
    parser.add_argument("--pilot", action="store_true",
                        help="Run a smaller candidate set with all judged positives for sampled queries")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    encode = encoder(args.assets, args.threads, args.max_tokens, args.encoder_file)
    summary, details, setup, queryTexts = [], [], [], {}
    for name in args.datasets:
        corpus, queries, qrels = loadCollection(name, args.assets)
        docIds, queryIds = sorted(corpus), sorted(qrels)
        if args.pilot:
            rng = np.random.default_rng(2026)
            queryIds = sorted(rng.choice(queryIds, 30, replace=False).tolist())
            relevant = {doc_id for qid in queryIds for doc_id in qrels[qid]}
            distractors = sorted(set(docIds) - relevant)
            sample = rng.choice(distractors, max(0, 640 - len(relevant)), replace=False)
            docIds = sorted(relevant.union(sample.tolist()))
        queryTexts[name] = {qid: {"text": queries[qid]["text"], "relevant": qrels[qid]} for qid in queryIds}
        docs, docSeconds = encode(
            ["search_document: " + (corpus[i].get("title", "") + " " + corpus[i]["text"]).strip() for i in docIds],
            f"{name} docs")
        qs, querySeconds = encode(["search_query: " + queries[i]["text"] for i in queryIds], f"{name} queries")
        with threadpool_limits(limits=1):
            fullDocs, fullQs = normalize(docs), normalize(qs)
            start = time.perf_counter()
            pca = PCA(n_components=max(DIMS), svd_solver="full").fit(fullDocs)
            fitSeconds = time.perf_counter() - start
            start = time.perf_counter()
            projectedDocs, projectedQs = pca.transform(fullDocs), pca.transform(fullQs)
            transformSeconds = time.perf_counter() - start
            conditions = [("full", 768, fullDocs, fullQs)]
            for dim in DIMS:
                conditions.extend([
                    ("prefix", dim, normalize(docs[:, :dim]), normalize(qs[:, :dim])),
                    ("pca", dim, normalize(projectedDocs[:, :dim]), normalize(projectedQs[:, :dim])),
                ])
            for method, dim, docArray, queryArray in conditions:
                row, scores = evaluate(name, method, dim, docArray, queryArray, docIds, queryIds, qrels)
                summary.append(row)
                details.extend(scores)
                print(name, method, dim, round(row["ndcg10"], 5), flush=True)
        setup.append({"dataset": name, "document_encode_seconds": docSeconds, "query_encode_seconds": querySeconds,
                      "pca_fit_seconds": fitSeconds, "pca_transform_seconds": transformSeconds})
        writeCsv(args.output / "summary.csv", summary)
        writeCsv(args.output / "per_query.csv", details)
        writeCsv(args.output / "setup_times.csv", setup)
        (args.output / "queries.json").write_text(json.dumps(queryTexts, indent=2), encoding="utf-8")
    metadata = {"model": MODEL, "revision": REVISION, "max_tokens": args.max_tokens, "encoding_threads": args.threads,
                "pilot": args.pilot,
                "encoder_file": args.encoder_file,
                "search_threads": 1, "platform": platform.platform(), "packages": {
                    name: version(name) for name in ("numpy", "scikit-learn", "onnxruntime", "tokenizers")}}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

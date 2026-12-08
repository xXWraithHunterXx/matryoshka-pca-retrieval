# Matryoshka and PCA retrieval experiment

Use 64-bit Python 3.12. The script runs on CPU and caches the model and public BEIR data under `assets/`. Run these PowerShell commands from the extracted folder. The reported full benchmark uses the int8 ONNX checkpoint and downloads roughly 135 MiB.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe matryoshka_experiment.py --threads 8 --max-tokens 96 --encoder-file model_int8.onnx --output reproduced_full
.\.venv\Scripts\python.exe plot_results.py reproduced_full/summary.csv --output reproduced_figures
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace the Python executable in the remaining commands with `.venv/bin/python`. In Colab, upload the Python files and requirements, then run the install and script commands with `!python`. Set `--threads 2` on a small runtime. A one-dataset smoke run can use `--datasets scifact --pilot`. Chart generation expects both collections.

For a shorter pilot, use `--pilot --output pilot_results`. The pilot selects 30 test queries per collection and includes all documents judged relevant to the selected queries. It fills a candidate pool smaller than 640 with sampled documents. Full-corpus and pilot scores describe different candidate sets.

To reproduce the supplied pilot configuration, run:

```bash
python matryoshka_experiment.py --threads 4 --max-tokens 96 --encoder-file model_int8.onnx --pilot --output reproduced_pilot
```

This configuration uses the published int8-weight ONNX model for encoding. The retrieved document and query vectors still use float32. Check `run_metadata.json` for the exact software versions and checkpoint revision.

- `summary.csv` contains the aggregate results for every method, width, and collection.
- `per_query.csv` contains the metric scores and top ten document IDs for each query and condition.
- `setup_times.csv` contains the document and query encoding times, PCA fitting time, and full PCA projection time.
- `queries.json` contains the test query texts and judged relevant document IDs.
- `run_metadata.json` records the checkpoint revision, token cap, thread settings, platform, and package versions.

Each row compares cosine similarity with a full scan over the official test collection. The evaluator uses linear relevance gains in nDCG, a relevance grade above zero for recall and MRR, and macro averages over queries with positive judgments. Search latency covers dot products and full sorting. It excludes model inference, PCA projection, and file I/O. Raw vector MiB excludes IDs, PCA parameters, and library overhead.

The paired charts and recording guide summarize the measured run. The ranking metrics should be reproducible to normal floating-point tolerance, subject to tiny ranking differences near numerical ties. CPU timing depends on your machine and current load. Use a separate output folder to preserve the original CSVs.

Dataset source: https://github.com/beir-cellar/beir

Checkpoint: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5

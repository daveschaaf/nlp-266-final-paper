# FinRank: earnings-call supervision for SEC filing retrieval

The paper compares **Base MPNet** and **LoRA trained** with HyST off and on. These four conditions use metadata-enriched passages. Two additional pretrained MPNet conditions omit enrichment. All six conditions rank the same 5,230 FinRank passages for all 1,185 questions. There is no reranking or gold injection during evaluation.

## Rebuild the paper from saved results

With Quarto, R (including `knitr` and `jsonlite`), and a LaTeX distribution installed, run this from the repository root:

```bash
quarto render paper/paper.qmd --to pdf
```

Rendering reads the saved CSV and frozen data summaries. It requires no GPU or model weights. The generated PDF is ignored by Git.

## Saved results and data

- `paper/paper.qmd`: paper source; its table reads `data/final-mpnet-results.csv`.
- `data/final-mpnet-results.csv`: six final conditions, with R@1, R@5, R@10, R@20, MRR, and nDCG@10 on a 0–100 scale.
- `data/synthetic-questions.jsonl`: all **561 accepted question–passage pairs**, including repeated questions (532 distinct after case/whitespace normalization). Each row includes the question, filing passage and metadata, issuer, training/validation split, and generation provenance. These are pipeline-accepted examples, not independently human-verified answers. No transcript text is added to this export. The export is about 1.6 MB and is included in Git.
- `data/finrank-8020-split.json`: frozen issuer split: 449 training pairs from 78 issuers and 112 validation pairs from 25 issuers, without issuer overlap.
- `data/experiments/finrank_training/matched-issuer-8020-v1/synthetic-general/retriever-source/`: frozen training records, four ranked negatives per question, validation pool, and training plan.
- `data/experiments/finrank_hyst_full/filters.jsonl`: frozen Nemotron extractions for every evaluation question. The evaluator rebuilds filters with `period_filters`; serialized historical filter fields are not used. Blank fields impose no restriction; excluded supporting passages remain misses.

Generation provenance remains in `finrank_synthesis/nemotron-original-100-v1/` and `finrank_training/pilot500-v1/batches/` under `data/experiments/`. The final training loader also uses `finrank_training/remark561-metadata-v1/records.jsonl.gz`; its historical name does not mean the reported experiment trained on remarks. MiniLM remains in the generation-screening pipeline only.

The upstream benchmark and attribution are in `data/FinRank/README.md`. The synthetic export preserves filing-source identifiers and original generation records; it does not grant a new license to underlying third-party source material.

## Environment

Run commands from the repository root. The original runs used Python 3.12 and Apple Silicon/MPS. The project includes MLX dependencies, so the complete environment targets Apple Silicon. Other devices are exposed by the training/evaluation CLI but were not the reported platform. Dependencies are declared in `pyproject.toml`; no exact environment lockfile is supplied.

```bash
uv sync
uv run python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-mpnet-base-v2")'
```

The second command downloads the pretrained model if needed. Training and evaluation use locally cached weights. Merged LoRA weights and optimizer states are excluded from Git; a fresh clone must train a checkpoint before running the LoRA evaluation.

## Reproduce training from the frozen inputs

This is the shortest route to the reported experiment. It does not rerun question generation or negative mining and does not need the source SQLite databases.

```bash
PYTHONPATH=src uv run python -m dearborn.training.finrank_retriever_lora \
  --source-dir data/experiments/finrank_training/matched-issuer-8020-v1/synthetic-general/retriever-source \
  --output-dir reproduction/general-mpnet \
  --device mps --learning-rate 2e-5 --epoch-validation
```

The frozen source includes `reranker_candidates.npy` because the shared trainer requires that input file; MPNet training does not train or evaluate a reranker. The frozen plan specifies six epochs, paired InfoNCE, two queries per batch, and four negatives per query. LoRA uses rank 8, alpha 16, dropout 0.05, and frozen base weights. The seed is 42. Checkpoint selection uses validation MRR at epoch boundaries from epochs 2–6. Every validation question ranks the same 14,387 passages from the 25 held-out issuers with HyST off. The reported run selected **step 675**, MRR **0.4150**. Numerical/platform differences can change a retrained checkpoint; inspect its `status.json` rather than assume it selected the same step.

The selected merged model is written to:

```text
reproduction/general-mpnet/enriched/retriever/lr-2e-05/best/
```

To validate frozen inputs without loading a model or starting training, add `--prepare-only` and use a separate output directory.

## Reproduce the six evaluation conditions

```bash
PYTHONPATH=src uv run python -m dearborn.training.finrank_mpnet_evaluate \
  --checkpoint reproduction/general-mpnet/enriched/retriever/lr-2e-05/best \
  --output-dir reproduction/evaluation \
  --device mps
```

Use a new evaluation output directory. The evaluator loads only MPNet, computes dot products of L2-normalized embeddings (cosine similarity), and maps the saved Nemotron extractions through `period_filters` and applies the resulting HyST filters without calling Nemotron. It preserves the original FinRank corpus order and first-occurrence metadata convention. It evaluates pretrained raw passages, pretrained enriched passages, and LoRA enriched passages, each with HyST off and on. An empty filtered pool remains empty.

Outputs include raw MPNet ranking arrays, the applied filters, a six-row `final-mpnet-results.csv`, per-question metrics, and a `plan.json` with hashes for the queries, raw/enriched corpora, filters, and checkpoint. It never overwrites the saved paper results. Compare its CSV to `data/final-mpnet-results.csv` by `(Condition, HyST)`; scores are rounded to two decimals. The evaluator was verified locally against the saved step-675 checkpoint: all 36 reported scores matched exactly at two decimals. This verifies evaluation, not a fresh training rerun.

The four enriched-passage conditions used in the main comparison should be checked against these saved values:

| MPNet | HyST | R@10 | R@20 |
|---|---|---:|---:|
| Pretrained | Off | 39.25 | 49.48 |
| General LoRA | Off | 42.95 | 52.44 |
| Pretrained | On | 44.42 | 55.44 |
| General LoRA | On | 44.21 | 53.07 |

## Reproduce the question export and mining provenance

```bash
PYTHONPATH=src uv run python src/export_synthetic_questions.py --output /tmp/synthetic-questions.jsonl
PYTHONPATH=src uv run python src/export_generation_cases.py --output /tmp/generation-cases.csv
```

The question export preserves all 561 records and their original question/passage text. It omits negative samples (available in the frozen source), and converts historical absolute generation paths into repository-relative paths.

The general mining code is `src/dearborn/training/finrank_8020_train.py`. Pretrained MPNet ranks eligible negatives by cosine similarity: up to two wrong-section passages, then wrong-issuer passages to reach four, with the documented PACCAR fallback. The code and frozen inputs preserve exact eligibility rules. For a fresh mining rerun, use a separate checkout, decompress `data/corpus.sqlite.gz` to `data/corpus.sqlite`, and remove only that checkout's `matched-issuer-8020-v1` output directory before running:

```bash
PYTHONPATH=src uv run python -m dearborn.training.finrank_8020_train \
  --queries synthetic --policy general --database data/corpus.sqlite --device mps
```

This command mines **and trains**; the frozen-input route above is preferred for reproducing the reported training set. Existing staged mining inputs are reused, so running it in the original checkout does not demonstrate fresh mining.

## Paired R@10 and MRR tests

To compute tests from a **new evaluation run**, export its per-question scores and point the R script at that directory:

```bash
uv run python src/export_paired_metrics.py \
  --evaluation-dir reproduction/evaluation \
  --output-dir reproduction/paired-tests
Rscript data/paired-recall-tests.R reproduction/paired-tests
```

This writes per-question inputs, provenance, and the twelve test results under `reproduction/paired-tests`, without replacing the paper’s saved data.


Run `Rscript data/paired-recall-tests.R` to regenerate `data/paired-recall-tests.csv`. The script uses only base R and reads `data/paired-recall-per-question.csv`: unrounded per-question R@10 and reciprocal-rank values for the same 1,185 question IDs in each of the four enriched conditions. `data/paired-recall-provenance.json` records the input evaluation hashes.

Each two-sided paired t-test tests whether the per-question mean difference is zero. Bonferroni correction is applied to the six comparisons separately for each metric (alpha = 0.05/6); this is not a single correction across all twelve tests. The paper sources the R script to calculate its table and inline values directly.

## Reproduction checks

The tracked-file workflow was checked in a clean repository snapshot using an existing Python environment: the 561-pair export and generation-outcome CSV reproduced byte-for-byte, frozen training inputs passed `--prepare-only`, both training/evaluation CLIs loaded, and the R tests ran. The final evaluator previously reproduced all 36 saved scores from the original step-675 checkpoint. No fresh six-epoch training run or clean dependency installation was performed for this audit.

The paired-data exporter completes the path from a new evaluation to the reported statistical tests. Model weights are external or regenerated; the dataset, split, negative samples, validation passages, saved HyST extractions, and analysis code are in the repository.

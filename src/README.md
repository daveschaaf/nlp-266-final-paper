# Runners for the paper

Run from the checkout root with the project dependencies installed and `src` on Python's import path. For example, `PYTHONPATH=src python -m dearborn.experiments.finrank_quantitative_baseline --help`.

| Result | Module under `dearborn` |
|---|---|
| FinRank full benchmark and supplied-metadata BM25 | `upstream.run_baselines` |
| Original project lexical baseline | `initial_baseline` |
| Quantitative retrieval baseline | `experiments.finrank_quantitative_baseline` |
| Metadata enrichment and filtering | `experiments.finrank_metadata_enrichment`, `experiments.finrank_hyst_filter`, `experiments.finrank_hyst_enriched` |
| Selector and blinded repetition audit | `extract.train_run`, `extract.selector_quality`, `experiments.boilerplate_similarity` |
| Remark screening and usefulness evaluation | `labeling.corpus_run`, `labeling.usefulness_comparison` |
| Passage matching and synthetic generation | `experiments.remark_filing_trial`, `training.finrank_pilot`, `experiments.finrank_summary_roundtrip`, `experiments.remark_generation_scale` |
| LoRA training and FinRank evaluation | `training.finrank_retriever_lora`, `training.finrank_reranker_lora`, `training.finrank_lora_evaluate` |

The original lexical entry point comes from Dearborn commit `bc4cb54`. FinRank's upstream benchmark runner and dataset attribution are included. The paper tables read the saved results under `data/`.

For corpus-dependent reruns, decompress the SQLite snapshots to their original filenames under `data/`. Neural runs also require the relevant model weights and platform runtimes. The original generation seed and 14 completed batch traces are included. From the checkout root, run `PYTHONPATH=src python -m dearborn.training.finrank_pilot plan` to rebuild the acceptance summary without model inference. Run `python src/export_generation_cases.py --output /tmp/generation-cases.csv` to regenerate the paper CSV. To start or resume unfinished generation, supply `--snapshot` and `--jev-package` to the pilot runner and use the decompressed databases. Some other historical artifacts retain paths to external models or inputs. Use a fresh output directory for reruns to protect the saved results.

## LoRA training

Run from the final repository with its dependencies installed (`peft` is already declared).
The two entry points share the frozen ablation data, negative samples, issuer split,
InfoNCE/BCE losses, and validation-MRR checkpoint selection.

```bash
PYTHONPATH=src python -m dearborn.training.finrank_retriever_lora --source-dir data/experiments/finrank_training/hard-negatives-ablation-v1 --output-dir data/experiments/finrank_training/synthetic-lora-v1 --prepare-only
PYTHONPATH=src python -m dearborn.training.finrank_retriever_lora --source-dir data/experiments/finrank_training/hard-negatives-ablation-v1 --output-dir data/experiments/finrank_training/synthetic-lora-v1 --device mps
PYTHONPATH=src python -m dearborn.training.finrank_reranker_lora --source-dir data/experiments/finrank_training/hard-negatives-ablation-v1 --output-dir data/experiments/finrank_training/synthetic-lora-v1 --device mps
```

For direct remarks:

```bash
PYTHONPATH=src python -m dearborn.training.finrank_retriever_lora --source-dir data/experiments/finrank_training/remark561-metadata-v1 --output-dir data/experiments/finrank_training/remarks-lora-v1 --device mps
PYTHONPATH=src python -m dearborn.training.finrank_reranker_lora --source-dir data/experiments/finrank_training/remark561-metadata-v1 --output-dir data/experiments/finrank_training/remarks-lora-v1 --device mps
```
 Source must contain `plan.json`, `records.jsonl.gz`,
`validation_pool.jsonl.gz`, `validation.json`, and `reranker_candidates.npy`.
Both frozen input sets are included in this repository. Historical absolute paths in
`plan.json` are retained as provenance; the LoRA runners read inputs from `--source-dir`
and do not use those paths. Model weights must already be cached.

Defaults: rank 8, alpha 16, dropout 0.05, learning rate 2e-5, metadata enrichment on.
The reported runs used learning rate 2e-5. Override with `--learning-rate`. Use a new output directory
when changing adapter settings. `--raw` disables enrichment. Only attention query/value
adapter weights train; base weights, including the reranker classification head, freeze.

Runs resume from `last.pt` (full unmerged model and optimizer state). `best/` contains
merged standard model weights for existing evaluation loaders; merging temporarily
requires a second model copy. These runners train only and do not automatically run
FinRank evaluation or change paper results.

LoRA integration smoke checks passed on Apple MPS using two training records and one
validation query from each dataset, with reduced validation pools. They cover both
trainers, finite losses, adapter updates with unchanged base weights, standard merged
checkpoint reload/inference, completed-run skipping, and interruption/resume after
one optimizer step. This validates execution, not retrieval quality or full-run memory.
Run again with `python tests/smoke_lora.py --device mps` from the repository root.
The test creates temporary fixtures/checkpoints and leaves their printed location for inspection.

Run the evaluator with the selected retriever and reranker checkpoints:

```bash
PYTHONPATH=src python -m dearborn.training.finrank_lora_evaluate \
  --training-dir data/experiments/finrank_training/synthetic-lora-v1 \
  --baseline data/experiments/finrank_metadata_enrichment/v1/results.json \
  --output-dir /tmp/finrank-synthetic-lora-full --device mps --full
```

Use `remarks-lora-v1` for direct remarks and omit `--full` for the 376-question
subset. For full untrained comparisons, replace the training-directory option
with `--untrained raw` or `--untrained enriched`. Give each condition a separate
output directory. Saved metrics and validation records are included. Regenerate
model checkpoints by running training in a fresh directory, then point evaluation
to that directory. Older training modules provide helpers imported by LoRA.

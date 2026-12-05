# Source code for the paper

The current experiment and reproduction commands are documented in the [repository README](../README.md).

- `dearborn.training.finrank_retriever_lora`: train MPNet from the frozen final inputs; use `--epoch-validation`.
- `dearborn.training.finrank_mpnet_evaluate`: evaluate the six MPNet-only conditions without a reranker.
- `dearborn.training.finrank_8020_train`: reconstruct the frozen mining pipeline from the source corpus and generation records.
- `export_synthetic_questions.py`: export the 561 accepted pairs with splits and provenance.
- `export_generation_cases.py`: regenerate the generation-outcomes CSV.

Some historically named modules, including `finrank_quantitative_baseline.py`, remain because the current runners import their shared helpers. Older reranker helpers also support generation screening or shared training infrastructure; their presence does not mean the final evaluation reranks passages.

- `export_paired_metrics.py`: convert fresh MPNet evaluation outputs to the R@10/MRR paired-test inputs.

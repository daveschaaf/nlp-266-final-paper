# Data for the final experiment

## Synthetic question–passage pairs

`synthetic-questions.jsonl` contains all **561 accepted pairs**, one JSON object per line. It is included in Git, not downloaded by the reproduction commands.

| Field | Contents |
|---|---|
| `id` | Stable training-pair identifier |
| `question` | Original accepted synthetic question |
| `split` | `train` (449 pairs) or `validation` (112 pairs) |
| `ticker` | Issuer identifier |
| `positive` | Filing passage text, passage ID, issuer, form, dates, section, and accession metadata |
| `provenance` | Repository-relative generation-run path and source case identifiers |

The split contains 78 training issuers and 25 validation issuers with no issuer overlap. There are 532 distinct questions after lowercasing and normalizing whitespace; repeated questions remain in the 561 training/validation records. The records are pipeline-accepted rather than independently human-verified labels. The separate audit’s corrected examples were not substituted into this dataset.

`finrank-8020-split.json` stores the issuer assignments. The frozen trainer inputs, including ranked negatives and 14,387 validation passages, are under `experiments/finrank_training/matched-issuer-8020-v1/synthetic-general/retriever-source/`.

## Evaluation and statistics

- `FinRank/`: the benchmark and its original attribution.
- `final-mpnet-results.csv`: six MPNet-only evaluation conditions on 1,185 questions.
- `paired-recall-per-question.csv`: unrounded per-question R@10 and reciprocal ranks for the four enriched conditions.
- `paired-recall-tests.R`: two-sided paired t-tests, with six-test Bonferroni correction separately for R@10 and MRR.
- `paired-recall-tests.csv`: saved test output.
- `paired-recall-provenance.json`: hashes and evaluation provenance for the paired inputs.

See the [repository README](../README.md) for training, evaluation, export, statistical-test, and paper-rendering commands. Model checkpoints are not committed.

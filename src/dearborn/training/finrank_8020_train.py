"""Run matched FinRank training conditions on the frozen issuer split."""
import argparse
from collections import Counter, defaultdict
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from dearborn.experiments.finrank_quantitative_baseline import DENSE, atomic_array, digest
from dearborn.training.finrank_hard_negatives import normalized, read_pool, render, validation_pool
from dearborn.training.finrank_pilot import atomic_json
from dearborn.training.finrank_retriever import checkpoint_hash

POLICIES = ("general", "filtered")
QUERIES = ("synthetic", "remarks")
REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "data/experiments"
TRAINING = ROOT / "finrank_training"
FROZEN = REPO / "data/finrank-8020-split.json"
RATE = "2e-5"
BEST = Path("enriched/retriever/lr-2e-05/best")
DEFAULT_DATABASE = REPO / "data/corpus.sqlite"


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_pairs(source, query_mode="synthetic"):
    runs = [
        ROOT / "finrank_synthesis/nemotron-original-100-v1",
        *sorted((TRAINING / "pilot500-v1/batches").glob("batch-*")),
    ]
    accepted = {
        (run.name, row["id"]): row
        for run in runs
        for row in json.loads((run / "summary.json").read_text())["results"]
        if row["status"] == "accepted"
    }
    records = read_rows(source / "records.jsonl.gz")
    used = set()
    for row in records:
        provenance, = row["provenance"]
        key = Path(provenance["source_run"]).name, provenance["case_id"]
        saved = accepted[key]
        if key in used or saved["passage_id"] != row["positive"]["passage_id"]:
            raise ValueError(f"Accepted-source mismatch: {key}")
        used.add(key)
        if query_mode == "synthetic":
            row["question"] = saved["question"]["question"]
    if len(records) != 561 or used != accepted.keys():
        raise ValueError("Expected all 561 accepted pairs")
    return records


def oracle_keys(passage):
    return (
        passage["form"],
        (passage["fiscal_year"], passage["fiscal_period"]),
        passage["ticker"],
        (passage["part"], passage["item"]),
    )



def eligible(rows, pool):
    by_period, by_peer, by_issuer_form, known = (defaultdict(list) for _ in range(4))
    texts = [normalized(p['text']) for p in pool]
    for row in rows:
        known[normalized(row['question'])].append(normalized(row['positive']['text']))
    for i, p in enumerate(pool):
        form, period, ticker, section = oracle_keys(p)
        if form and ticker and all(section):
            by_issuer_form[ticker, form].append(i)
            if all(period):
                by_period[ticker, form, period].append(i)
                by_peer[form, period, section].append(i)
    results = []
    for row in rows:
        p = row['positive']
        form, period, ticker, section = oracle_keys(p)
        year = p['filing_year']
        excluded = set(known[normalized(row['question'])])
        pools = {
            'general': ([], []),
            'filtered': ([], []),
        }
        if form and ticker and all(section) and all(period):
            pools['general'] = (
                [i for i in by_period[ticker, form, period]
                 if oracle_keys(pool[i])[3] != section and texts[i] not in excluded],
                [i for i in by_peer[form, period, section]
                 if pool[i]['ticker'] != ticker and texts[i] not in excluded],
            )
        if form and ticker and all(section) and year:
            local = by_issuer_form[ticker, form]
            pools['filtered'] = (
                [i for i in local if pool[i]['filing_year'] and pool[i]['filing_year'] != year
                 and oracle_keys(pool[i])[3] == section and texts[i] not in excluded],
                [i for i in local if pool[i]['filing_year'] == year
                 and oracle_keys(pool[i])[3] != section and texts[i] not in excluded],
            )
        results.append(pools)
    return results, texts



def fallback(row, pool, texts, by_issuer, known):
    p = row["positive"]
    _, _, ticker, section = oracle_keys(p)
    excluded = known[normalized(row["question"])]
    return [
        i for i in by_issuer[ticker]
        if pool[i]["filing_year"] == p["filing_year"]
        and pool[i]["form"] != p["form"]
        and all(oracle_keys(pool[i])[3])
        and oracle_keys(pool[i])[3] != section
        and texts[i] not in excluded
    ]


def choose(pools, texts, scores, policy):
    selected, seen = [], set()
    order = [sorted(group, key=lambda i: (-scores[i], i)) for group in pools]

    def take(group, count, category):
        added = 0
        for i in order[group]:
            if added == count or len(selected) == 4:
                break
            if texts[i] in seen:
                continue
            seen.add(texts[i])
            selected.append((i, category))
            added += 1

    if policy == "general":
        take(0, 2, "different_section")
        take(1, 4, "different_issuer")
        take(0, 4, "different_section")
    else:
        # Reserve an exclusive year candidate when taking a shared text
        # would prevent the other group from meeting its initial quota.
        section_texts = {texts[i] for i in order[1]}
        section_quota = min(2, len(section_texts))
        for i in order[0]:
            if len(selected) == 2:
                break
            if texts[i] in seen:
                continue
            if len(section_texts - seen - {texts[i]}) < section_quota:
                continue
            seen.add(texts[i])
            selected.append((i, "different_filing_year"))
        take(1, 2, "different_section")
        eligible = sorted(
            [(i, "different_filing_year") for i in order[0]]
            + [(i, "different_section") for i in order[1]],
            key=lambda entry: (-scores[entry[0]], entry[0], entry[1]),
        )
        for i, category in eligible:
            if len(selected) == 4:
                break
            if texts[i] not in seen:
                seen.add(texts[i])
                selected.append((i, category))
        take(2, 4, "same_year_different_form_section")
    if len(selected) != 4:
        raise ValueError("Four distinct eligible hard negatives required")
    return selected


def candidate_sets(rows, pool, policy):
    groups, texts = eligible(rows, pool)
    by_issuer, known = defaultdict(list), defaultdict(set)
    for i, passage in enumerate(pool):
        by_issuer[passage["ticker"]].append(i)
    for row in rows:
        known[normalized(row["question"])].add(normalized(row["positive"]["text"]))
    pairs = []
    for row, group in zip(rows, groups):
        first, second = group[policy]
        extra = []
        if policy == "filtered" and len({texts[i] for i in first + second}) < 4:
            extra = fallback(row, pool, texts, by_issuer, known)
        pairs.append((first, second, extra))
    return pairs, texts


def encode(model, texts):
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


def mine(rows, pool, pairs, texts, vectors, model, model_indices=None):
    queries = encode(model, [r["question"] for r in rows])
    counts = Counter()
    for row, groups, query in zip(rows, pairs, queries):
        ids = sorted({i for group in groups for i in group})
        offsets = ids if model_indices is None else [model_indices[i] for i in ids]
        scores = dict(zip(ids, vectors[offsets] @ query))
        selected = choose(groups, texts, scores, row["mining_policy"])
        row["negatives"] = [
            dict(pool[i], category=category, mining_score=float(scores[i]))
            for i, category in selected
        ]
        counts.update(category for _, category in selected)
    return dict(counts)


def base_embeddings(output, partition, pool, model):
    rendered = [render(p, True) for p in pool]
    fingerprint = digest([DENSE, [p["passage_id"] for p in pool], rendered])
    cache = output / f"base-{partition}-{fingerprint[:16]}.npy"
    if not cache.exists():
        atomic_array(cache, encode(model, rendered))
    return np.load(cache, mmap_mode="r")


def prepare(destination, output, mode, policy, component, model_path, device, database):
    from sentence_transformers import SentenceTransformer

    split = json.loads(FROZEN.read_text())
    rows = load_pairs(TRAINING / "remark561-metadata-v1", mode)
    for row in rows:
        row["split"] = split["issuers"][row["ticker"]]
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] == "validation"]
    train_issuers = {r["ticker"] for r in train}
    held_issuers = {r["ticker"] for r in held}
    if (len(train), len(held), len(train_issuers), len(held_issuers)) != (449, 112, 78, 25) or train_issuers & held_issuers:
        raise ValueError("Unexpected frozen split")
    train_pool = read_pool(database, train_issuers)
    held_pool = read_pool(database, held_issuers)
    train_groups, train_texts = candidate_sets(train, train_pool, policy)
    model = SentenceTransformer(str(model_path), device=device, local_files_only=True)
    for row in train:
        row["mining_policy"] = policy

    if component == "retriever":
        held_groups, held_texts = candidate_sets(held, held_pool, "general")
        for row in held:
            row["mining_policy"] = "general"
        base_train = base_embeddings(output, "train", train_pool, model)
        counts = mine(train, train_pool, train_groups, train_texts, base_train, model)
        base_held = base_embeddings(output, "validation", held_pool, model)
        mine(held, held_pool, held_groups, held_texts, base_held, model)
    else:
        # Reuse the fixed validation negatives for comparable loss curves.
        mpnet_source = destination.parent / "retriever-source"
        frozen_held = {r["id"]: r["negatives"] for r in read_rows(
            mpnet_source / "records.jsonl.gz"
        ) if r["split"] == "validation"}
        for row in held:
            row["negatives"] = frozen_held[row["id"]]
        indices = sorted({i for pairs in train_groups for group in pairs for i in group})
        vectors = encode(model, [render(train_pool[i], True) for i in indices])
        counts = mine(train, train_pool, train_groups, train_texts, vectors, model,
                      {i: j for j, i in enumerate(indices)})
        del vectors

    _, validation, _ = validation_pool(rows, held_pool)
    val_index = {p["text"]: i for i, p in enumerate(validation)}
    known = defaultdict(set)
    for row in held:
        known[normalized(row["question"])].add(val_index[row["positive"]["text"]])
        if not all(n["text"] in val_index for n in row["negatives"]):
            raise ValueError("Validation negative is outside the validation corpus")
    golds = [sorted(known[normalized(row["question"])]) for row in held]
    queries = encode(model, [r["question"] for r in held])
    passages = encode(model, [render(p, True) for p in validation])
    heads = np.argsort(-(queries @ passages.T), axis=1, kind="stable")[:, :20]

    plan = {
        "request": {
            "version": "matched-issuer-8020-v1", "query_mode": mode,
            "negative_policy": policy, "seed": split["seed"],
            "epochs": 6 if component == "retriever" else 3,
            "evaluate_every_steps": 25, "temperature": .05, "retriever_batch_size": 2,
            "reranker_batch_size": 8, "reranker_max_length": 512,
            "selection": "Highest validation MRR, earliest tie",
            "mining_model": str(model_path),
            "mining_model_hash": checkpoint_hash(model_path) if isinstance(model_path, Path) else None,
            "split_sha256": digest(split),
        },
        "counts": {"train": len(train), "validation": len(held), "negative_counts": counts},
    }
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "source"
        staged.mkdir()
        for name, values in (("records", rows), ("validation_pool", validation)):
            with gzip.open(staged / f"{name}.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in values:
                    stream.write(json.dumps(row) + "\n")
        atomic_json(staged / "validation.json", {"query_ids": [r["id"] for r in held], "golds": golds})
        atomic_array(staged / "reranker_candidates.npy", heads)
        with (staged / "records.jsonl.gz").open("rb") as stream:
            plan["records_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        atomic_json(staged / "plan.json", plan)
        staged.rename(destination)


def run_stage(output, mode, policy, component, model_path, device, database):
    condition = output / f"{mode}-{policy}"
    condition.mkdir(exist_ok=True)
    source = condition / f"{component}-source"
    if not source.exists():
        # Run mining in a separate process so all model memory is released before training.
        subprocess.run(
            [sys.executable, "-u", "-m", "dearborn.training.finrank_8020_train",
             "--device", device, "--database", str(database), "--prepare-stage",
             mode, policy, component, str(model_path)], check=True,
        )
    plan = json.loads((source / "plan.json").read_text())["request"]
    expected_hash = checkpoint_hash(model_path) if isinstance(model_path, Path) else None
    if plan["mining_model_hash"] != expected_hash or plan["split_sha256"] != digest(json.loads(FROZEN.read_text())):
        raise ValueError(f"Saved mining inputs changed for {mode}/{policy}/{component}")
    print(f"Training {mode}/{policy}/{component}", flush=True)
    subprocess.run(
        [sys.executable, "-u", "-m", f"dearborn.training.finrank_{component}_lora",
         "--source-dir", str(source), "--output-dir", str(condition / component),
         "--device", device, "--learning-rate", RATE,
         *(["--epoch-validation"] if component == "retriever" else [])],
        check=True, cwd=REPO,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--queries", choices=QUERIES, default="synthetic")
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--prepare-stage", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = TRAINING / "matched-issuer-8020-v1"
    if args.prepare_stage:
        mode, policy, component, model = args.prepare_stage
        if mode not in QUERIES or policy not in POLICIES or component not in ("retriever", "reranker"):
            parser.error("Invalid internal preparation stage")
        model_path = model if component == "retriever" else Path(model)
        prepare(output / f"{mode}-{policy}" / f"{component}-source",
                output, mode, policy, component, model_path, args.device, args.database.resolve())
        return

    output.mkdir(exist_ok=True)
    with (output / "sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for policy in (args.policy,) if args.policy else POLICIES:
            run_stage(output, args.queries, policy, "retriever", DENSE, args.device,
                      args.database.resolve())


if __name__ == "__main__":
    main()

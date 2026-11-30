"""Extend the verified full FinRank baselines with query-derived filters."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from dearborn.finrank import INDEX, METADATA, RECORDS, TEXT
from dearborn.retrieval.metadata import enrich_passage
from dearborn.training.finrank_pilot import atomic_json
from .finrank_generation_run import ROOT
from .finrank_hyst_enriched import keep, rerank
from .finrank_hyst_filter import MODEL, extract
from .finrank_quantitative_baseline import CROSS, digest, metrics_for
from .finrank_source_recovery import source_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-filters", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--stage", choices=["extract", "rank"], required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    seed = args.seed_filters.read_bytes()
    ids = [json.loads(line)["id"] for line in seed.splitlines()]
    quantitative = {r["id"] for r in RECORDS if r["reasoning_type"] == "Quantitative"}
    assert len(ids) == len(quantitative) == 376 and set(ids) == quantitative
    assert len(RECORDS) == 1185 and len(TEXT) == 5230
    cache = out / "filters.jsonl"
    with (out / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not cache.exists():
            cache.write_bytes(seed.rstrip(b"\n") + b"\n")
        if cache.read_bytes().splitlines()[:376] != seed.splitlines():
            raise ValueError("Seed filters differ from the existing run")
        if args.stage == "extract":
            extract(RECORDS, cache, MODEL)
            return
        cached_ids = [json.loads(line)["id"] for line in cache.read_text().splitlines()]
        if len(cached_ids) != 1185 or set(cached_ids) != {r["id"] for r in RECORDS}:
            raise ValueError("Complete filter extraction before ranking")
        filters = extract(RECORDS, cache, MODEL)
        evaluate(out, filters, args.device, hashlib.sha256(cache.read_bytes()).hexdigest())


def evaluate(out, filters, device, filter_hash):
    from sentence_transformers import CrossEncoder

    experiments = ROOT / "data/experiments"
    full = experiments / "finrank_full_lora"
    reference = json.loads((experiments / "finrank_metadata_enrichment/v1/results.json").read_text())
    labels = source_labels(RECORDS, INDEX)
    enriched = [enrich_passage(t, labels[i], reference["plan"]["issuer_display_names"])
                for i, t in enumerate(TEXT)]
    golds = [{INDEX[p["text"]] for p in r["passages"] if p["text"].strip()} for r in RECORDS]
    query_hash = digest([r["question"] for r in RECORDS])
    protocol = dict(query_sha256=query_hash, filters_sha256=filter_hash, top_k=20, baselines={})
    rankings = {}
    baseline_metrics = {}
    for mode, texts in (("raw", TEXT), ("enriched", enriched)):
        directory = full / mode
        baseline = json.loads((directory / "results.json").read_text())
        plan = baseline["protocol"]
        assert plan["query_sha256"] == query_hash and plan["corpus_sha256"] == digest(texts)
        assert plan["top_k"] == 20 and plan["untrained"] == mode
        path = directory / "dense_rankings.npy"
        protocol["baselines"][mode] = hashlib.sha256(path.read_bytes()).hexdigest()
        dense = np.load(path)
        assert dense.shape == (len(RECORDS), len(TEXT))
        rankings[mode] = [[int(j) for j in row if keep(filters[r["id"]], METADATA[j])]
                          for r, row in zip(RECORDS, dense)]
        baseline_metrics[mode] = baseline["trained_both"]["gold_passage_metrics"]
    plan_path = out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != protocol:
        raise ValueError("Ranking inputs changed. Use a fresh output directory.")
    atomic_json(plan_path, protocol)
    model = CrossEncoder(CROSS, device=device, local_files_only=True)
    results = {}
    for mode, texts in (("raw", TEXT), ("enriched", enriched)):
        print(f"Reranking {mode} filtered candidates", flush=True)
        ranked = rerank(mode, rankings[mode], RECORDS, texts, model, out)
        results[mode] = metrics_for(ranked, RECORDS, golds)
        print(json.dumps(results[mode]["metrics"]), flush=True)
    atomic_json(out / "results.json", dict(protocol=protocol, baselines=baseline_metrics,
                                           filtered=results))


if __name__ == "__main__":
    main()

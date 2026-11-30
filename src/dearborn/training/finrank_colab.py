"""Run the synthetic-data expansion in isolated CUDA workers."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from .finrank_pilot import DEFAULT, atomic_json, collect, prepare, prepare_batch
from dearborn.experiments.finrank_summary_roundtrip import (
    generate_stage, retrieval_stage, jev_stage, report,
)

CUDA_MODELS = {
    "generator": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "verifier": "autotrust/AutoTrust-JEV-27B-v1.1",
    "verifier_quantization": "bitsandbytes-nf4-double-quant-bf16-head",
    "verifier_revision": "ae156900e9f338e423042b89e25d0fd8093064d4",
}
STAGES = {"generate": generate_stage, "retrieve": retrieval_stage, "jev": jev_stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run", *STAGES])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=1)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.action in STAGES:
        plan = json.loads((out / "plan.json").read_text())
        STAGES[args.action](out, plan)
        return

    if args.max_batches < 1 or out == DEFAULT or DEFAULT in out.parents:
        parser.error("Use a separate expansion directory and a positive batch limit.")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "expansion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = sorted(p.parent for p in (DEFAULT / "batches").glob("batch-*/plan.json"))
        if len(prior) != 14:
            raise ValueError("Stage all 14 original batches to count old accepts and exclude used remarks.")
        plan = prepare(out, target=1000, count=2200, seed=43, additional_seeds=prior)
        status = collect(out, plan)
        print(json.dumps({key: status[key] for key in ("accepted_unique", "remaining")}), flush=True)
        if args.action == "plan" or status["remaining"] == 0:
            return

        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 22 * 1024**3:
            raise RuntimeError("Select an L4 or larger CUDA GPU with at least 22 GiB of reported memory.")
        handled = 0
        for index in range((len(plan["candidates"]) + 99) // 100):
            batch = prepare_batch(out, plan, index, Path("cuda"), Path("cuda"))
            path = batch / "plan.json"
            frozen = json.loads(path.read_text())
            if frozen.get("cuda_models", CUDA_MODELS) != CUDA_MODELS:
                raise ValueError("CUDA model configuration changed. Use a fresh output directory.")
            frozen.update(cuda_models=CUDA_MODELS, skip_generation_failures=True)
            atomic_json(path, frozen)
            if (batch / "summary.json").exists() and not report(batch, frozen):
                continue
            for stage in STAGES:
                subprocess.run([sys.executable, "-u", "-m", "dearborn.training.finrank_colab",
                                stage, "--output-dir", str(batch)], check=True)
            if report(batch, frozen):
                raise RuntimeError(f"Incomplete batch {index}. Inspect the stage logs and rerun to resume.")
            status = collect(out, plan)
            print(f"Accepted {status['accepted_unique']}/{plan['target']}", flush=True)
            handled += 1
            if not status["remaining"] or handled >= args.max_batches:
                return
        raise RuntimeError("Candidate pool exhausted before reaching 1,000 accepted pairs.")


if __name__ == "__main__":
    main()

"""Launch from the assignment root with PYTHONPATH=. and a CUDA-enabled Python."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import cs336_basics.train as tr

out = Path(__file__).resolve().parent
reference = out.parent / "tinystories_tuned_20261211"
spec = importlib.util.spec_from_file_location("tuned_experiment", reference / "experiment.py")
tuned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuned)

def main():
    config = json.loads((reference / "run.json").read_text())
    args = argparse.Namespace(**config["arguments"])
    horizon = args.max_steps
    args.max_steps = 2560
    args.rope_theta = None
    args.resume_from = None
    args.log_path = out / "metrics.csv"
    args.checkpoint_out = str(out / "checkpoint.pt")
    args.save_every = args.max_steps
    model_config = {key: getattr(args, key) for key in
                    ("vocab_size", "context_length", "num_layers", "d_model", "num_heads", "d_ff", "rope_theta")}
    torch.manual_seed(config["seed"])
    without = tr.TransformerLM(**model_config)
    torch.manual_seed(config["seed"])
    with_rope = tr.TransformerLM(**(model_config | {"rope_theta": config["arguments"]["rope_theta"]}))
    assert all(layer.attn.rope is None for layer in without.layers)
    assert all(layer.attn.rope is not None for layer in with_rope.layers)
    a, b = without.state_dict(), with_rope.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    del without, with_rope, a, b
    tuned.write_json(out / "run.json", dict(arguments=vars(args), seed=config["seed"],
        validation_seed=config["validation_seed"], schedule_horizon=horizon,
        token_budget=args.batch_size * args.context_length * args.max_steps,
        matmul_precision=config["matmul_precision"], reference=str(reference)))
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    def learning_rate(step, peak, floor, warmup, run_steps):
        return tuned.schedule(step, peak, floor, warmup, horizon)
    with patch.object(tr, "evaluate", tuned.fixed_eval), patch.object(tr, "get_lr_cosine_schedule", learning_rate):
        tr.train(args)
    baseline_rows = tuned.rows(reference / "b16_lr0.001" / "metrics.csv") + tuned.rows(reference / "metrics.csv")
    baseline = {r["step"]: r for r in baseline_rows}
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step","tokens","with_rope","without_rope","difference"])
        for r in tuned.rows(args.log_path):
            ref = baseline[r["step"]]
            assert float(ref["lr"]) == float(r["lr"])
            on, off = float(ref["val_loss"]), float(r["val_loss"])
            writer.writerow([r["step"], int(r["step"])*args.batch_size*args.context_length, on, off, off-on])

if __name__ == "__main__":
    main()

"""Run from the assignment root with PYTHONPATH=. and CUDA PyTorch."""
import argparse
import csv
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import cs336_basics.train as tr

out = Path(__file__).resolve().parent
template = out.parent / "tinystories_tuned_20261211"
spec = importlib.util.spec_from_file_location("previous", template / "experiment.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
config = json.loads((template / "run.json").read_text())
args = argparse.Namespace(**config["arguments"])
args.checkpoint_out = str(out / "checkpoint.pt")
args.resume_from = None
args.log_path = out / "metrics.csv"
tokens_per_step = args.batch_size * args.context_length
dataset_tokens = Path(args.train_data).stat().st_size // 2
args.max_steps = math.ceil(dataset_tokens / tokens_per_step)
args.eval_every = 1000
args.save_every = 2500

def save(model, optimizer, iteration, dest):
    rng = np.random.get_state()
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration,
                 numpy_rng=(rng[0], torch.from_numpy(rng[1].astype(np.int64)), *rng[2:]))
    temp = out / "checkpoint.tmp"
    torch.save(state, temp)
    os.replace(temp, dest)
    if iteration in (10000, 25000, 50000, 75000, 100000, 125000):
        os.link(dest, out / f"step_{iteration}.pt")

def main():
    start = time.monotonic()
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if Path(args.checkpoint_out).exists():
        args.resume_from = args.checkpoint_out
        checkpoint = torch.load(args.resume_from, map_location="cpu")
        typ, bits, *tail = checkpoint["numpy_rng"]
        np.random.set_state((typ, bits.numpy().astype(np.uint32), *tail))
        args.log_path = out / f"metrics_resume_{time.time_ns()}.csv"
        del checkpoint
    else:
        previous.write_json(out/"run.json", dict(arguments=vars(args), seed=config["seed"],
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), matmul_precision="high",
            dataset_tokens=dataset_tokens, token_budget=args.max_steps*tokens_per_step,
            validation_seed=config["validation_seed"], final_comparison_seed=20261211))
    print(f"Training to step {args.max_steps}, {args.max_steps*tokens_per_step} tokens.", flush=True)
    with patch.object(tr, "evaluate", previous.fixed_eval), patch.object(tr, "save_checkpoint", save):
        tr.train(args)
    checkpoint = torch.load(args.checkpoint_out, map_location="cpu")
    assert checkpoint["iteration"] == args.max_steps
    keys = ["vocab_size","context_length","d_model","num_layers","num_heads","d_ff","rope_theta"]
    model = tr.TransformerLM(**{k:getattr(args,k) for k in keys})
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)
    val = np.memmap(args.val_data, dtype=np.uint16, mode="r")
    score = previous.fixed_eval(model, val, args, seed_value=20261211, windows=1024)
    assert math.isfinite(score)
    previous.write_json(out/"result.json", dict(step=checkpoint["iteration"], tokens=tokens_per_step*args.max_steps,
        validation_loss=score, perplexity=math.exp(score), last_session_seconds=time.monotonic()-start))
    print("Final validation loss:", score, flush=True)

if __name__ == "__main__":
    main()

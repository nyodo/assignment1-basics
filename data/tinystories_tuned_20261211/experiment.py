"""Run from the assignment root with PYTHONPATH=. and CUDA PyTorch."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import cs336_basics.train as tr
from cs336_basics.generate import generate
from cs336_basics.tokenizer import Tokenizer

out = Path(__file__).resolve().parent
base_dir = Path("data/tinystories_baseline_20261211")
base = json.loads((base_dir / "run.json").read_text())
base_args = base["arguments"]
budget = 40_960_000
pilot_budget = 2_097_152
warmup_tokens = 262_144
seed = 336
evaluate = tr.evaluate
schedule = tr.get_lr_cosine_schedule
torch.set_float32_matmul_precision("high")

def fixed_eval(model, val, args, seed_value=7101, windows=256):
    previous = np.random.get_state()
    np.random.seed(seed_value)
    try:
        ea = argparse.Namespace(**vars(args))
        ea.num_eval_batches = windows // ea.batch_size
        return evaluate(model, val, ea)
    finally:
        np.random.set_state(previous)

def arguments(batch, lr, directory):
    tokens_per_step = batch * base_args["context_length"]
    return argparse.Namespace(**(base_args | dict(
        batch_size=batch, max_lr=lr, min_lr=lr/10, max_steps=budget//tokens_per_step,
        warmup_steps=warmup_tokens//tokens_per_step, num_eval_batches=256//batch,
        eval_every=1_048_576//tokens_per_step, save_every=8_388_608//tokens_per_step,
        checkpoint_out=str(directory/"checkpoint.pt"), log_path=directory/"metrics.csv")))

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")

def compare_models(args):
    val = np.memmap(args.val_data, dtype=np.uint16, mode="r")
    eot = "<|endoftext|>"
    tok_dir = Path("data/tinystories_bpe_10k")
    tokenizer = Tokenizer.from_files(tok_dir/"vocab.json", tok_dir/"merges.json", special_tokens=[eot])
    scores = {}
    sections = []
    for name, ckpt in [("old", base_dir/"checkpoint.pt"), ("tuned", out/"checkpoint.pt")]:
        model = tr.TransformerLM(**{k: getattr(args, k) for k in
            ["vocab_size","context_length","d_model","num_layers","num_heads","d_ff","rope_theta"]}).to(args.device)
        model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
        scores[name] = fixed_eval(model, val, args, seed_value=20261211, windows=1024)
        model.eval()
        for number, prompt in enumerate(["Once upon a time, there was a little dog who", "Mia lost her red ball. She looked under the bed, but"]):
            torch.manual_seed(9300+number)
            ids = tokenizer.encode(prompt)
            completion = generate(model, ids, context_length=args.context_length, eos_id=tokenizer.id_by_bytes[eot.encode()],
                                  max_new_tokens=128, temperature=0.8, top_p=0.9)
            sections.append(name + "\n" + tokenizer.decode(ids + completion))
    (out/"samples.txt").write_text("\n\n".join(sections)+"\n")
    return scores

def main():
    states = {}
    trials = []
    for batch in [32, 16]:
        for lr in [3e-4, 1e-3, 3e-3]:
            directory = out/f"b{batch}_lr{lr:g}"
            directory.mkdir(exist_ok=True)
            args = arguments(batch, lr, directory)
            horizon = args.max_steps
            args.max_steps = pilot_budget//(batch*args.context_length)
            np.random.seed(seed)
            torch.manual_seed(seed)
            print(f"pilot batch={batch} lr={lr:g}", flush=True)
            started = time.perf_counter()
            with patch.object(tr, "evaluate", fixed_eval), patch.object(tr,"get_lr_cosine_schedule",
                    lambda step, peak, floor, warm, end: schedule(step, peak, floor, warm, horizon)):
                tr.train(args)
            loss = float(rows(args.log_path)[-1]["val_loss"])
            states[batch,lr] = np.random.get_state()
            trials.append(dict(batch=batch, peak_lr=lr, val_loss=loss, seconds=time.perf_counter()-started))
            write_json(out/"trials.json", trials)
    best = min((r for r in trials if math.isfinite(r["val_loss"])), key=lambda r:r["val_loss"])
    batch, lr = best["batch"], best["peak_lr"]
    pilot_dir = out/f"b{batch}_lr{lr:g}"
    args = arguments(batch, lr, out)
    args.resume_from = str(pilot_dir/"checkpoint.pt")
    print(f"winner batch={batch} lr={lr:g} loss={best['val_loss']:.4f}", flush=True)
    write_json(out/"run.json", dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        matmul_precision="high", seed=seed, token_budget=budget, pilot_tokens=pilot_budget,
        validation_seed=7101, final_comparison_seed=20261211, arguments=vars(args)))
    np.random.set_state(states[batch,lr])
    with patch.object(tr,"evaluate",fixed_eval):
        tr.train(args)
    scores = compare_models(args)
    write_json(out/"comparison.json", scores)
    print(scores, flush=True)

if __name__ == "__main__":
    main()

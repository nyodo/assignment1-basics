import numpy as np
import argparse
import torch
import csv
import time
from pathlib import Path
from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.data_loading import get_batch
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import clip_gradients, cross_entropy
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


@torch.no_grad()
def evaluate(model, val_data, args):
    # TODO model.eval()，从 val_data 取几批，算平均 loss
    model.eval()
    total_loss = 0.0
    num_batches = 0
    while num_batches < args.num_eval_batches:
        x, y = get_batch(
            val_data, args.batch_size, args.context_length, args.device
        )
        loss = cross_entropy(model(x), y)
        total_loss += loss.item()
        num_batches += 1
    # TODO model.train()，然后返回平均值
    model.train()
    return total_loss / num_batches


def train(args):
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode="r")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    optimizer = AdamW(
        model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay
    )

    start_step = 0
    if args.resume_from is not None:
        start_step = load_checkpoint(args.resume_from, model, optimizer)

    log_path = args.log_path or Path(args.checkpoint_out).with_suffix(".csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("x", encoding="utf-8", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["step", "elapsed_s", "lr", "train_loss", "val_loss"])
        started_at = time.perf_counter()

        model.train()
        for step in range(start_step, args.max_steps):
            lr = get_lr_cosine_schedule(
                step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch(
                train_data, args.batch_size, args.context_length, args.device
            )
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(x), y)
            loss.backward()
            clip_gradients(model.parameters(), args.max_grad_norm)
            optimizer.step()

            iteration = step + 1
            if iteration % args.eval_every == 0 or iteration == args.max_steps:
                val_loss = evaluate(model, val_data, args)
                train_loss = loss.item()
                elapsed_s = time.perf_counter() - started_at
                writer.writerow([iteration, elapsed_s, lr, train_loss, val_loss])
                log_file.flush()
                print(f"step={iteration} train={train_loss:.4f} val={val_loss:.4f}")

            if iteration % args.save_every == 0 or iteration == args.max_steps:
                save_checkpoint(model, optimizer, iteration, args.checkpoint_out)

def parse_args():
    parser = argparse.ArgumentParser(description="Train a Transformer LM")

    # 数据和存档
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--checkpoint-out", required=True)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--device", default="cpu")

    # 模型结构
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=192)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)

    # 训练和优化器
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # 验证和保存频率
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--num-eval-batches", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-path", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

import argparse
import json
from pathlib import Path

import torch

from cs336_basics.model import TransformerLM, softmax
from cs336_basics.tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model, prompt_ids, *, context_length, eos_id,
    max_new_tokens, temperature=1.0, top_p=1.0,
):
    device = next(model.parameters()).device
    tokens = list(prompt_ids)
    generated = []

    for _ in range(max_new_tokens):
        # 外层 [] 加出 batch 维度，输入形状为 [1, T]
        context = tokens[-context_length:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)[0, -1]  # [vocab_size]

        next_id = sample_next(logits, temperature, top_p)
        if next_id == eos_id:
            break

        generated.append(next_id)
        tokens.append(next_id)

    return generated

def sample_next(logits, temperature, top_p):
    # TODO 除以 temperature
    logits = logits / temperature
    # TODO 用 softmax 得到概率分布
    probs = softmax(logits, dim=-1)
    # TODO 按照 top_p 过滤掉概率较小的 token
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative_probs >= top_p
    mask[1:] = mask[:-1].clone()  # 保留第一个 token
    mask[0] = False  # 保留第一个 token
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()  # 重新归一化

    # TODO 用 torch.multinomial 从剩下的 token 中采样一个
    next_id = torch.multinomial(sorted_probs, num_samples=1).item()
    return sorted_indices[next_id].item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue a story with a trained Transformer LM.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Training config (defaults to run.json beside the checkpoint).")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("data/tinystories_bpe_10k"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not args.prompt.strip():
        parser.error("--prompt must contain some text")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if not args.temperature > 0:
        parser.error("--temperature must be positive")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")

    config_path = args.config or args.checkpoint.with_name("run.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))["arguments"]
    model = TransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=config["rope_theta"],
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()

    eot = "<|endoftext|>"
    tokenizer = Tokenizer.from_files(
        args.tokenizer_dir / "vocab.json", args.tokenizer_dir / "merges.json", special_tokens=[eot]
    )
    prompt_ids = tokenizer.encode(args.prompt)
    completion_ids = generate(
        model, prompt_ids, context_length=config["context_length"],
        eos_id=tokenizer.id_by_bytes[eot.encode("utf-8")], max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_p=args.top_p,
    )
    print(tokenizer.decode(prompt_ids + completion_ids))


if __name__ == "__main__":
    main()

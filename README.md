# CS336 Spring 2025 Assignment 1: Basics

## Try the trained TinyStories model

This 22.7M-parameter Transformer continues English story prompts. It was trained on 541M TinyStories tokens. The tokenizer and model configuration are included in the repository. With `git`, `curl`, and `uv` installed, run the following on a CPU:

```sh
git clone https://github.com/nyodo/assignment1-basics.git
cd assignment1-basics
curl -fL --retry 3 -o data/tinystories_full_20261211/tinystories-22m.pt \
  https://github.com/nyodo/assignment1-basics/releases/download/tinystories-22m-v1/tinystories-22m.pt
OMP_NUM_THREADS=2 uv run python -m cs336_basics.generate \
  --checkpoint data/tinystories_full_20261211/tinystories-22m.pt \
  --prompt "Mia lost her red ball. She looked under the bed, but" --max-new-tokens 128
```

Download the weights once (86.6 MiB), then rerun the last command with your own prompt. For a CUDA-enabled PyTorch installation, add `--device cuda`. The [release](https://github.com/nyodo/assignment1-basics/releases/tag/tinystories-22m-v1) includes the checkpoint's SHA-256 checksum.

## Assignment

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```


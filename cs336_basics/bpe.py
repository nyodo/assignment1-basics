from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from os import PathLike
from pathlib import Path

import regex as re

Word = tuple[bytes, ...]
Pair = tuple[bytes, bytes]

PRETOKEN_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

def _count_pretokens(input_path: str | PathLike[str], special_tokens: list[str]) -> Counter[Word]:
    pattern = "|".join(re.escape(token) for token in special_tokens)

    text = Path(input_path).read_text(encoding="utf-8")
    if special_tokens:
        segments = re.split(pattern, text)
    else:
        segments = [text]

    counter: Counter[Word] = Counter()
    for seg in segments:
        for match in PRETOKEN_PATTERN.finditer(seg):
            t = match.group()
            word = tuple(bytes([b]) for b in t.encode("utf-8"))
            counter[word] += 1
    return counter


class _PairPositions:
    """Index pair occurrences by stable positions within weighted pre-tokens."""

    def __init__(self, word_counts: Counter[Word]) -> None:
        self.counts: Counter[Pair] = Counter()
        self._positions: dict[Pair, set[int]] = defaultdict(set)
        self._symbols: list[bytes] = []
        self._previous: list[int] = []
        self._following: list[int] = []
        self._weights: list[int] = []

        for word, count in word_counts.items():
            if len(word) < 2:
                continue
            start = len(self._symbols)
            end = start + len(word)
            self._symbols.extend(word)
            self._weights.extend([count] * len(word))

            # Position IDs stay in left-to-right order. A missing neighbor is -1.
            self._previous.extend(range(start - 1, end - 1))
            self._following.extend(range(start + 1, end + 1))
            self._previous[start] = -1
            self._following[end - 1] = -1
            for left in range(start, end - 1):
                self._add_edge(left)

    def _add_edge(self, left: int) -> Pair:
        pair = (self._symbols[left], self._symbols[self._following[left]])
        self._positions[pair].add(left)
        self.counts[pair] += self._weights[left]
        return pair

    def _remove_edge(self, left: int) -> Pair:
        pair = (self._symbols[left], self._symbols[self._following[left]])
        positions = self._positions[pair]
        positions.remove(left)
        if positions:
            self.counts[pair] -= self._weights[left]
        else:
            del self._positions[pair]
            del self.counts[pair]
        return pair

    def merge(self, pair: Pair, merged: bytes) -> set[Pair]:
        affected = {pair}
        positions = self._positions[pair]
        for left in sorted(positions):
            if left not in positions:
                # An earlier merge consumed this overlapping occurrence.
                continue
            right = self._following[left]
            previous = self._previous[left]
            following = self._following[right]

            if previous != -1:
                affected.add(self._remove_edge(previous))
            self._remove_edge(left)
            if following != -1:
                affected.add(self._remove_edge(right))

            self._symbols[left] = merged
            self._following[left] = following
            self._symbols[right] = b""
            self._previous[right] = self._following[right] = -1

            if following != -1:
                self._previous[following] = left
                affected.add(self._add_edge(left))
            if previous != -1:
                affected.add(self._add_edge(previous))
        return affected


@dataclass(frozen=True, slots=True)
class _PairCandidate:
    count: int
    pair: Pair

    def __lt__(self, other: "_PairCandidate") -> bool:
        # Reverse both comparisons so heapq pops the largest count and pair first.
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


class _PairQueue:
    def __init__(self, counts: Counter[Pair]) -> None:
        self._counts = counts
        self._rebuild()

    def _rebuild(self) -> None:
        self._heap = [_PairCandidate(count, pair) for pair, count in self._counts.items()]
        heapify(self._heap)

    def pop_best(self) -> Pair:
        while self._heap:
            candidate = heappop(self._heap)
            if candidate.count == self._counts[candidate.pair]:
                return candidate.pair
        raise RuntimeError("No current candidate for a non-empty pair count table")

    def refresh(self, affected: set[Pair]) -> None:
        for pair in affected:
            count = self._counts[pair]
            if count:
                heappush(self._heap, _PairCandidate(count, pair))
        # Bound the space used by stale entries on long runs.
        if len(self._heap) > 2 * len(self._counts):
            self._rebuild()


def train_bpe(
    input_path: str | PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    *,
    use_heap: bool = True,
) -> tuple[dict[int, bytes], list[Pair]]:
    """Train BPE. Set use_heap=False to choose each merge by scanning the counts."""
    vocab = {i: bytes([i]) for i in range(256)}
    for i, token in enumerate(special_tokens, start=256):
        vocab[i] = token.encode("utf-8")
    merges: list[Pair] = []
    positions = _PairPositions(_count_pretokens(input_path, special_tokens))
    queue = _PairQueue(positions.counts) if use_heap else None

    while len(vocab) < vocab_size and positions.counts:
        if queue is None:
            best_pair, _ = max(positions.counts.items(), key=lambda item: (item[1], item[0]))
        else:
            best_pair = queue.pop_best()

        merged = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[len(vocab)] = merged
        affected = positions.merge(best_pair, merged)
        if queue is not None:
            queue.refresh(affected)

    return vocab, merges

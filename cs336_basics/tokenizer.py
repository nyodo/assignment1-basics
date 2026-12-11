import json
from collections.abc import Iterable, Iterator
from pathlib import Path
import regex as re
from cs336_basics.bpe import PRETOKEN_PATTERN, Pair


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[Pair],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)  # ID -> bytes，解码时用
        self.id_by_bytes = {token: token_id for token_id, token in vocab.items()}
        self.merge_rank = {pair: rank for rank, pair in enumerate(merges)}
        self.special_tokens = list(special_tokens or [])

        for token in self.special_tokens:
            if token.encode("utf-8") not in self.id_by_bytes:
                new_id = max(self.vocab.keys()) + 1
                self.vocab[new_id] = token.encode("utf-8")
                self.id_by_bytes[token.encode("utf-8")] = new_id

        specials = sorted(self.special_tokens, key=len, reverse=True)
        self._special_pattern = None
        if specials:
            alternatives = "|".join(re.escape(token) for token in specials)
            self._special_pattern = re.compile(f"({alternatives})")
        # 先留出可能横跨块尾的特殊 token，再留出预分词的右侧上下文。
        self._lookahead = max(map(len, specials), default=0) + 3

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        raw_vocab = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
        raw_merges = json.loads(Path(merges_filepath).read_text(encoding="utf-8"))

        vocab = {int(key): bytes.fromhex(value) for key, value in raw_vocab.items()}
        merges = [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in raw_merges]
        return cls(vocab, merges, special_tokens)

    def _encode_pretoken(self, text: str) -> list[int]:
        word = [bytes([byte]) for byte in text.encode("utf-8")]

        while len(word) > 1:
            min_rank = float("inf")
            positions: list[int] = []
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merge_rank.get(pair)
                if rank is None:
                    continue
                if rank < min_rank:
                    min_rank = rank
                    positions = [i]
                elif rank == min_rank:
                    positions.append(i)
            if not positions:
                break

            new_word: list[bytes] = []
            # cursor 指向原 word 中第一个还没处理的位置。
            cursor = 0
            for i in positions:
                if i < cursor:
                    continue
                new_word += word[cursor:i]
                new_word += [word[i] + word[i + 1]]
                cursor = i + 2
            new_word += word[cursor:]
            word = new_word

        return [self.id_by_bytes[token] for token in word]

    def _iter_pieces_with_end(self, text: str) -> Iterator[tuple[int, str, bool]]:
        """Yield each piece with its end offset in text and its special-token flag."""
        pieces = self._special_pattern.split(text) if self._special_pattern else [text]
        offset = 0
        for piece in pieces:
            if piece in self.special_tokens:
                yield offset + len(piece), piece, True
            else:
                for match in PRETOKEN_PATTERN.finditer(piece):
                    yield offset + match.end(), match.group(), False
            offset += len(piece)

    def _encode_piece(self, piece: str, is_special: bool) -> list[int]:
        if is_special:
            return [self.id_by_bytes[piece.encode("utf-8")]]
        return self._encode_pretoken(piece)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for _, piece, is_special in self._iter_pieces_with_end(text):
            ids += self._encode_piece(piece, is_special)
        return ids

    def decode(self, ids: list[int]) -> str:
        # 先根据 ID 查出所有 bytes 并拼接，
        # 再对整串 bytes 做 UTF-8 解码，使用 errors="replace"。
        bytes_seq = b""
        for token_id in ids:
            if token_id not in self.vocab:
                bytes_seq += b"\xef\xbf\xbd"  # U+FFFD REPLACEMENT CHARACTER
            else:
                bytes_seq += self.vocab[token_id]
        return bytes_seq.decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Yield the IDs for a text stream in the same order as encode()."""
        if "" in self.special_tokens:
            raise ValueError("Streaming requires non-empty special tokens")

        pending = ""
        for chunk in iterable:
            pending += chunk
            safe_end = len(pending) - self._lookahead
            if safe_end <= 0:
                continue

            consumed = 0
            for end, piece, is_special in self._iter_pieces_with_end(pending):
                if end > safe_end:
                    break
                yield from self._encode_piece(piece, is_special)
                consumed = end

            # 删到最后一个已编码片段的末尾，保留跨过安全线的整个片段。
            pending = pending[consumed:]

        yield from self.encode(pending)

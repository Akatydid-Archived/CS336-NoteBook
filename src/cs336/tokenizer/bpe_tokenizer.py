from __future__ import annotations

import os
from typing import Any
import regex as re
from collections import defaultdict
from collections.abc import Iterator
from tqdm import tqdm


class BPETokenizer:
    BYTE_VOCAB_SIZE = 256
    READ_CHUNK_SIZE = 1024 * 1024
    COMMON_WORD_PATTERN = re.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, vocab_size: int, special_tokens: list[str], text_separate_tokens: list[str]):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens
        self.text_separate_tokens = text_separate_tokens
        self.vocabulary: dict[int, bytes] = {}
        self.merges: list[tuple[bytes, bytes]] = []
        self._special_token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, bytes] = {}
        self._token_bytes_to_id: dict[bytes, int] = {}
        self._single_byte_token_ids: list[int] = []
        self._merge_ranks: dict[tuple[bytes, bytes], int] = {}
        self._merge_ranks_by_id: dict[tuple[int, int], int] = {}
        self._pair_to_merged_id: dict[tuple[int, int], int] = {}
        self._special_token_pattern: re.Pattern[str] | None = None

    def train(
        self,
        file_path: str
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        self.vocabulary = {
            i: bytes([i]) for i in range(self.BYTE_VOCAB_SIZE)
        }
        word_and_count: dict[str, int] = self._pre_tokenization(
            file_path, self.special_tokens
        )
        word_encodings: dict[str, list[int]] = {}
        for word in word_and_count.keys():
            word_encodings[word] = list(word.encode("utf-8"))

        # add special token into vocabulary
        next_token_id = self.BYTE_VOCAB_SIZE
        for i, special_token in enumerate(self.special_tokens):
            self.vocabulary[next_token_id] = special_token.encode("utf-8")
            next_token_id += 1

        def _count_pairs(word_and_count, word_encodings) -> dict[tuple[int, int], int]:
            pair_counts = defaultdict(int)
            for word, count in word_and_count.items():
                tokens = word_encodings[word]
                for i in range(len(tokens) - 1):
                    pair_counts[(tokens[i], tokens[i + 1])] += count
            return pair_counts

        self.merges = []
        target_merges = self.vocab_size - next_token_id
        
        with tqdm(total=target_merges, desc="Training BPE Merges", unit="merge") as pbar:
            while next_token_id < self.vocab_size:
                pair_counts = _count_pairs(word_and_count, word_encodings)
                if not pair_counts:
                    pbar.write("No more pairs to merge. Stopping early.")
                    break
                
                # Select the next pair to merge.
                # 1. Highest frequency.
                # 2. If tied, lexicographically smallest merged byte sequence.
                merge_pair = min(
                    pair_counts.keys(),
                    key=lambda pair: (
                        -pair_counts[pair],
                        self.vocabulary[pair[0]] + self.vocabulary[pair[1]],
                    ),
                )

                # Add new pair into vocabulary
                self.vocabulary[next_token_id] = (
                    self.vocabulary[merge_pair[0]] + self.vocabulary[merge_pair[1]]
                )

                # update word_encodings
                for word, tokens in word_encodings.items():
                    new_tokens = []
                    i = 0
                    while i < len(tokens):
                        if (
                            i + 1 < len(tokens)
                            and tokens[i] == merge_pair[0]
                            and tokens[i + 1] == merge_pair[1]
                        ):
                            new_tokens.append(next_token_id)
                            i += 2
                        else:
                            new_tokens.append(tokens[i])
                            i += 1
                    word_encodings[word] = new_tokens

                self.merges.append((self.vocabulary[merge_pair[0]], self.vocabulary[merge_pair[1]]))
                next_token_id += 1
                pbar.update(1)

        self._rebuild_token_caches()

        return self.vocabulary, self.merges

    def _rebuild_token_caches(self) -> None:
        self._id_to_token = dict(self.vocabulary)
        self._token_bytes_to_id = {token_bytes: token_id for token_id, token_bytes in self.vocabulary.items()}
        self._single_byte_token_ids = [
            self._token_bytes_to_id[bytes([byte_index])]
            for byte_index in range(self.BYTE_VOCAB_SIZE)
        ]
        self._merge_ranks = {merge: rank for rank, merge in enumerate(self.merges)}
        self._merge_ranks_by_id = {}
        self._pair_to_merged_id = {}
        for rank, (left_token, right_token) in enumerate(self.merges):
            left_id = self._token_bytes_to_id[left_token]
            right_id = self._token_bytes_to_id[right_token]
            self._merge_ranks_by_id[(left_id, right_id)] = rank
            self._pair_to_merged_id[(left_id, right_id)] = self._token_bytes_to_id[left_token + right_token]

        self._special_token_to_id = {
            special_token: self._token_bytes_to_id[special_token.encode("utf-8")]
            for special_token in self.special_tokens
            if special_token.encode("utf-8") in self._token_bytes_to_id
        }
        self._special_token_pattern = None

    def _get_special_token_pattern(self) -> re.Pattern[str] | None:
        if not self.special_tokens:
            return None
        if self._special_token_pattern is not None:
            return self._special_token_pattern
        sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in sorted_tokens)
        self._special_token_pattern = re.compile(f"({pattern})")
        return self._special_token_pattern

    class _EncodedTokenSequence:
        def __init__(self, tokenizer: "BPETokenizer", content: str):
            self._tokenizer = tokenizer
            self._content = content

        def __iter__(self):
            yield from self._tokenizer._iter_encode_ids(self._content)

        def __len__(self):
            return sum(1 for _ in self)

        def __eq__(self, other):
            from itertools import zip_longest

            if isinstance(other, BPETokenizer._EncodedTokenSequence):
                other_iter = iter(other)
            elif isinstance(other, (list, tuple)):
                other_iter = iter(other)
            else:
                try:
                    other_iter = iter(other)
                except TypeError:
                    return False

            sentinel = object()
            for left_item, right_item in zip_longest(iter(self), other_iter, fillvalue=sentinel):
                if left_item is sentinel or right_item is sentinel:
                    return False
                if left_item != right_item:
                    return False
            return True

        def __repr__(self):
            return f"EncodedTokenSequence(len={len(self)})"

    def _iter_encode_ids(self, content: str) -> Iterator[int]:
        special_pattern = self._get_special_token_pattern()
        special_token_set = set(self.special_tokens)

        def _yield_segment(segment: str) -> Iterator[int]:
            if not segment:
                return
            if segment in special_token_set:
                yield self._special_token_to_id[segment]
                return
            for match in self.COMMON_WORD_PATTERN.finditer(segment):
                word = match.group(0)
                yield from self._encode_bytes(word.encode("utf-8"))

        if special_pattern is None:
            yield from _yield_segment(content)
            return

        last_end = 0
        for match in special_pattern.finditer(content):
            start, end = match.span()
            if start > last_end:
                yield from _yield_segment(content[last_end:start])
            yield self._special_token_to_id[match.group(0)]
            last_end = end

        if last_end < len(content):
            yield from _yield_segment(content[last_end:])

    def _encode_bytes(self, byte_sequence: bytes) -> Iterator[int]:
        if not byte_sequence:
            return

        tokens = [self._single_byte_token_ids[byte_value] for byte_value in byte_sequence]
        if not self._merge_ranks_by_id:
            yield from tokens
            return

        while True:
            best_rank = None
            best_index = None
            for index in range(len(tokens) - 1):
                pair = (tokens[index], tokens[index + 1])
                rank = self._merge_ranks_by_id.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index

            if best_index is None:
                break

            merged_token_id = self._pair_to_merged_id[(tokens[best_index], tokens[best_index + 1])]
            tokens = tokens[:best_index] + [merged_token_id] + tokens[best_index + 2 :]

        yield from tokens

    def _token_to_id(self, token_bytes: bytes) -> int:
        try:
            return self._token_bytes_to_id[token_bytes]
        except KeyError as exc:
            raise KeyError(f"Token bytes not found in vocabulary: {token_bytes!r}") from exc

    def encode(self, content: str):
        if not self.vocabulary:
            raise ValueError("Tokenizer vocabulary is empty. Train or load vocabulary before encoding.")

        if not self._id_to_token:
            self._rebuild_token_caches()

        return BPETokenizer._EncodedTokenSequence(self, content)

    def decode(self, content: Iterator[int] | list[int] | tuple[int, ...]):
        if not self._id_to_token:
            self._rebuild_token_caches()

        decoded_bytes = bytearray()
        for token_id in content:
            decoded_bytes.extend(self._id_to_token[token_id])
        try:
            return decoded_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return decoded_bytes.decode("latin-1")

    def encode_iterable(self, iterable):
        for chunk in iterable:
            yield from self.encode(chunk)

    def _pre_tokenization(
        self, file_path: str, special_tokens: list[str]
    ) -> dict[str, int]:
        special_tokens_set = set(special_tokens) if special_tokens else set()
        
        def _remove_special_mask_in_block(text_chunk):
            if special_tokens:
                special_pattern = r"(" + "|".join(re.escape(token) for token in special_tokens) + r")"
                text_blocks = re.split(special_pattern, text_chunk)
            else:
                text_blocks = [text_chunk]

            for block in text_blocks:
                if block:
                    yield block

        word_count = defaultdict(int)
        for text_chunk in self._chunk_document_streaming(
            file_path, self.READ_CHUNK_SIZE, self.text_separate_tokens
        ):
            for block in _remove_special_mask_in_block(text_chunk):
                if block in special_tokens_set:
                    continue
                for matched_word_str in self.COMMON_WORD_PATTERN.finditer(block):
                    word_level_token = matched_word_str.group(0)
                    word_count[word_level_token] += 1
        return word_count

    @staticmethod
    def _chunk_document_streaming(
        file_path: str,
        chunk_size: int = 1048576,
        text_separate_tokens: list[str] | None = None,
    ) -> Iterator[str]:
        if not file_path:
            raise ValueError("[Error] file path must not be empty.")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"[Error] file does not exist: {file_path}")
        if not os.path.isfile(file_path):
            raise ValueError("[Error] file path must be file type.")

        separators = [token for token in (text_separate_tokens or []) if token]
        if not separators:
            with open(file_path, "r", encoding="utf-8") as f:
                while True:
                    block = f.read(chunk_size)
                    if not block:
                        break
                    yield block
            return

        max_separator_len = max(len(token) for token in separators)

        def _safe_prefix_end(buffer: str) -> int:
            preserve_len = 0
            limit = min(max_separator_len, len(buffer))
            for suffix_len in range(limit, 0, -1):
                suffix = buffer[-suffix_len:]
                if any(token.startswith(suffix) for token in separators):
                    preserve_len = suffix_len
                    break
            return len(buffer) - preserve_len

        leftover = ""
        with open(file_path, "r", encoding="utf-8") as f:
            while True:
                block = f.read(chunk_size)
                if not block:
                    break
                block = leftover + block
                safe_end = _safe_prefix_end(block)
                if safe_end:
                    yield block[:safe_end]
                    leftover = block[safe_end:]
                else:
                    leftover = block
        if leftover:
            yield leftover

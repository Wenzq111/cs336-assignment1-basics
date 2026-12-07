"""Train a byte-level byte-pair encoding (BPE) tokenizer.

Training starts from GPT-2-style pre-tokens represented as UTF-8 bytes. Each
unique pre-token is stored only once and carries its corpus frequency as a
weight. During merge learning, pair frequencies and pair-to-sequence locations
are updated incrementally: selecting a merge only affects sequences that
actually contain the selected pair.

The implementation deliberately separates corpus pre-tokenization from merge
learning. The former can be parallelized across file ranges, while the latter
is deterministic and uses a lazy heap to avoid scanning every pair each round.
"""

from __future__ import annotations

import heapq
import multiprocessing
import os
from collections import Counter

import regex

from .pretokenization_example import find_chunk_boundaries


# A Pair always contains the two adjacent tokens considered for one merge.
# A Sequence is the current tokenization of one unique pre-token. Its items
# start as one-byte tokens and can become longer byte strings after merges.
Pair = tuple[bytes, bytes]
Sequence = tuple[bytes, ...]
# A task contains (path, inclusive start byte, exclusive end byte, specials).
PretokenizationTask = tuple[str, int, int, list[str]]

# The pre-tokenization pattern specified in the assignment handout. The third-
# party regex module is required for Unicode properties such as \p{L}.
_PRETOKEN_PATTERN = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
# Reusing these objects avoids allocating a new one-byte bytes object whenever
# the same input byte appears in another pre-token.
_BYTE_TOKENS = tuple(bytes([value]) for value in range(256))


class _PairCandidate:
    """A snapshot of a pair's frequency used by the lazy selection heap.

    ``heapq`` is a min-heap, while BPE needs the greatest ``(count, pair)``
    according to the assignment's ordering. Reversing both comparisons makes
    the desired candidate come out first: highest frequency wins, and ties are
    resolved in favor of the lexicographically greater byte-string pair.

    Counts change after merges, so an entry can become stale. Entries are not
    removed eagerly; ``_pop_best_pair`` validates them against the authoritative
    ``pair_counts`` mapping before accepting one.
    """

    __slots__ = ("count", "pair")

    def __init__(self, count: int, pair: Pair) -> None:
        self.count = count
        self.pair = pair

    def __lt__(self, other: _PairCandidate) -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def _count_pretokens(text: str, special_tokens: list[str]) -> Counter[bytes]:
    """Return corpus frequencies of UTF-8 encoded ordinary pre-tokens.

    Special tokens are split as literal strings before the GPT-2 pattern runs.
    Because ``split`` removes the delimiters, special tokens neither contribute
    ordinary pre-tokens nor allow a pair to cross from one segment into another.
    The caller adds them to the vocabulary separately.
    """
    if special_tokens:
        # Prefer longer literals when special tokens overlap. Escaping each literal
        # before adding regex alternation is essential for tokens containing "|".
        # Escaping after joining would instead disable the intended alternation.
        ordered_tokens = sorted(special_tokens, key=len, reverse=True)
        splitter = regex.compile("|".join(regex.escape(token) for token in ordered_tokens))
        segments = splitter.split(text)
    else:
        segments = [text]

    counts: Counter[bytes] = Counter()
    for segment in segments:
        # BPE never sees pairs spanning two regex matches. Encoding each match
        # separately preserves that boundary when non-ASCII text becomes multiple
        # UTF-8 bytes.
        for match in _PRETOKEN_PATTERN.finditer(segment):
            counts[match.group().encode("utf-8")] += 1
    return counts


def _pretokenize_file_chunk(task: PretokenizationTask) -> Counter[bytes]:
    """Read and pre-tokenize one ``[start, end)`` byte range.

    Each worker opens the path itself instead of sharing a file object with
    other processes. Returning a compact Counter avoids sending the chunk's
    text or every individual pre-token through inter-process communication.
    """
    input_path, start, end, special_tokens = task
    with open(input_path, "rb") as input_file:
        input_file.seek(start)
        chunk = input_file.read(end - start)
    # Chunk boundaries are aligned to an ASCII special token, which is also a
    # UTF-8 character boundary. The corpora for this assignment are valid UTF-8.
    return _count_pretokens(chunk.decode("utf-8", errors="ignore"), special_tokens)


def _make_pretokenization_tasks(
    input_path: str,
    special_tokens: list[str],
    num_processes: int,
) -> list[PretokenizationTask]:
    """Create independent file ranges with approximately balanced byte sizes.

    The first special token is used only to align the coarse file chunks. Every
    special token is still recognized later by ``_count_pretokens``. With no
    special tokens there is no safe document delimiter to seek to, so the whole
    file is kept as one task rather than risking a split inside UTF-8 text.
    """
    with open(input_path, "rb") as input_file:
        if special_tokens:
            boundaries = find_chunk_boundaries(
                input_file,
                desired_num_chunks=num_processes,
                split_special_token=special_tokens[0].encode("utf-8"),
            )
        else:
            input_file.seek(0, os.SEEK_END)
            file_size = input_file.tell()
            boundaries = [0, file_size]

    return [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if start < end
    ]


def _collect_pretoken_counts(
    input_path: str,
    special_tokens: list[str],
    num_processes: int,
) -> Counter[bytes]:
    """Aggregate local pre-token counts using serial or parallel processing.

    Parallelism is confined to this expensive, embarrassingly parallel stage.
    ``imap_unordered`` is safe because adding integer counts is commutative;
    merge learning itself remains serial and deterministic.
    """
    tasks = _make_pretokenization_tasks(input_path, special_tokens, num_processes)
    counts: Counter[bytes] = Counter()

    if num_processes == 1 or len(tasks) <= 1:
        for task in tasks:
            counts.update(_pretokenize_file_chunk(task))
        return counts

    # Workers return only local pre-token counts rather than transferring all text.
    with multiprocessing.Pool(processes=num_processes) as pool:
        for local_counts in pool.imap_unordered(_pretokenize_file_chunk, tasks):
            counts.update(local_counts)
    return counts


def _sequence_pair_counts(sequence: Sequence) -> Counter[Pair]:
    """Count adjacent pairs within one unique pre-token sequence.

    Repeated pairs in one sequence are counted separately. The sequence's
    corpus weight is applied by the caller when updating global frequencies.
    """
    return Counter(zip(sequence, sequence[1:]))


def _update_pair_count(
    pair: Pair,
    delta: int,
    word_index: int,
    pair_counts: Counter[Pair],
    pair_locations: dict[Pair, set[int]],
    heap: list[_PairCandidate],
) -> None:
    """Apply one weighted sequence-level change to the global pair index.

    ``delta`` is positive when adding a merged sequence's new pairs and negative
    when removing its old pairs. ``pair_counts`` stores total corpus frequency,
    whereas ``pair_locations`` stores only which unique sequences contain a pair;
    those locations let the next merge avoid visiting unaffected sequences.

    Every positive current count receives a new heap snapshot. Older snapshots
    are harmless because they are checked for freshness when popped.
    """
    updated_count = pair_counts.get(pair, 0) + delta
    if updated_count < 0:
        raise RuntimeError("Pair-count bookkeeping produced a negative frequency.")

    if updated_count == 0:
        pair_counts.pop(pair, None)
    else:
        pair_counts[pair] = updated_count
        # Old heap entries are intentionally left in place and validated when popped.
        heapq.heappush(heap, _PairCandidate(updated_count, pair))

    if delta > 0:
        pair_locations.setdefault(pair, set()).add(word_index)
    else:
        locations = pair_locations.get(pair)
        if locations is not None:
            locations.discard(word_index)
            if not locations:
                pair_locations.pop(pair, None)


def _merge_pair(sequence: Sequence, pair: Pair) -> Sequence:
    """Merge all non-overlapping occurrences of a pair from left to right.

    Consuming two tokens after a successful match is important for overlapping
    cases. For example, merging ``(a, a)`` in ``(a, a, a)`` produces ``(aa, a)``
    rather than allowing the middle token to participate in two merges.
    """
    merged: list[bytes] = []
    index = 0
    while index < len(sequence):
        if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
            merged.append(pair[0] + pair[1])
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return tuple(merged)


def _pop_best_pair(
    heap: list[_PairCandidate],
    pair_counts: Counter[Pair],
) -> Pair | None:
    """Return the current best pair, discarding obsolete heap snapshots.

    A heap entry is current only when its pair still exists and its recorded
    count equals the authoritative global count. ``None`` means that no valid
    candidates remain, even if stale heap objects were present initially.
    """
    while heap:
        candidate = heapq.heappop(heap)
        if pair_counts.get(candidate.pair) == candidate.count:
            return candidate.pair
    return None


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer and return its vocabulary and merges.

    Args:
        input_path: Path to the UTF-8 training corpus.
        vocab_size: Maximum final vocabulary size, including base bytes and special tokens.
        special_tokens: Literal strings treated as hard boundaries and standalone vocabulary items.
        **kwargs: Set ``num_processes`` to parallelize pre-tokenization. The default is 1.

    Returns:
        The ID-to-bytes vocabulary and byte-pair merges in creation order.
    """
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256 for the initial byte vocabulary.")
    if any(token == "" for token in special_tokens):
        raise ValueError("Special tokens must be non-empty strings.")

    num_processes = int(kwargs.get("num_processes", 1))
    if num_processes < 1:
        raise ValueError("num_processes must be at least 1.")

    # IDs 0..255 always represent the corresponding one-byte values. Special
    # tokens receive subsequent IDs and are deduplicated by their UTF-8 bytes.
    # This keeps the vocabulary one-to-one when the same special is repeated.
    vocab: dict[int, bytes] = {value: _BYTE_TOKENS[value] for value in range(256)}
    existing_tokens = set(vocab.values())
    for special_token in special_tokens:
        token_bytes = special_token.encode("utf-8")
        if token_bytes not in existing_tokens:
            vocab[len(vocab)] = token_bytes
            existing_tokens.add(token_bytes)

    if len(vocab) > vocab_size:
        raise ValueError("vocab_size is too small for the base bytes and special tokens.")

    pretoken_counts = _collect_pretoken_counts(os.fspath(input_path), special_tokens, num_processes)
    if len(vocab) == vocab_size or not pretoken_counts:
        return vocab, []

    # Store each unique pre-token once and use its corpus frequency as a weight.
    # One-token sequences can never contribute an adjacent pair or be affected
    # by a merge, so omitting them does not change any learned result.
    sequences: list[Sequence] = []
    weights: list[int] = []
    for token_bytes, weight in pretoken_counts.items():
        sequence = tuple(_BYTE_TOKENS[value] for value in token_bytes)
        if len(sequence) >= 2:
            sequences.append(sequence)
            weights.append(weight)

    # Build the authoritative pair statistics once. If a pair occurs ``count``
    # times in a unique sequence with corpus weight ``weight``, its contribution
    # is ``count * weight``. The location index records sequence IDs, not every
    # occurrence position, which is sufficient for whole-sequence updates.
    pair_counts: Counter[Pair] = Counter()
    pair_locations: dict[Pair, set[int]] = {}
    for word_index, (sequence, weight) in enumerate(zip(sequences, weights)):
        for pair, count in _sequence_pair_counts(sequence).items():
            pair_counts[pair] += count * weight
            pair_locations.setdefault(pair, set()).add(word_index)

    heap = [_PairCandidate(count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []

    while len(vocab) < vocab_size and pair_counts:
        # The heap may contain stale snapshots, but the selected pair is always
        # validated against pair_counts before any state is changed.
        best_pair = _pop_best_pair(heap, pair_counts)
        if best_pair is None:
            break

        merges.append(best_pair)
        vocab[len(vocab)] = best_pair[0] + best_pair[1]

        # Only sequences containing the selected pair can change in this round.
        # For each affected sequence, completely remove its old weighted pair
        # contributions, perform the merge, then add its new contributions. This
        # keeps counts and locations synchronized without rescanning the corpus.
        affected_words = list(pair_locations.get(best_pair, ()))
        for word_index in affected_words:
            old_sequence = sequences[word_index]
            weight = weights[word_index]

            for pair, count in _sequence_pair_counts(old_sequence).items():
                _update_pair_count(
                    pair,
                    -count * weight,
                    word_index,
                    pair_counts,
                    pair_locations,
                    heap,
                )

            new_sequence = _merge_pair(old_sequence, best_pair)
            sequences[word_index] = new_sequence

            for pair, count in _sequence_pair_counts(new_sequence).items():
                _update_pair_count(
                    pair,
                    count * weight,
                    word_index,
                    pair_counts,
                    pair_locations,
                    heap,
                )

        # The selected pair is merged everywhere and should no longer remain.
        pair_counts.pop(best_pair, None)
        pair_locations.pop(best_pair, None)

        # Bound memory used by stale lazy-heap entries after many updates.
        if len(heap) > 4 * len(pair_counts) + 1024:
            heap = [_PairCandidate(count, pair) for pair, count in pair_counts.items()]
            heapq.heapify(heap)

    return vocab, merges

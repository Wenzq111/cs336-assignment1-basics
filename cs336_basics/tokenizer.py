"""Tokenizer encoding and decoding using a trained byte-level BPE model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator


class Tokenizer:
    """Encode text as token IDs and decode token IDs back into text."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        """Construct a tokenizer from a vocabulary and ordered merges.

        Implementation checklist:
            1. Store the vocabulary and merges.
            2. Add any supplied special tokens that are missing from the
               vocabulary, without creating duplicate token IDs or values.
            3. Build the reverse vocabulary mapping from token bytes to IDs.
            4. Build an efficient representation of merge ranks. Earlier
               merges must take precedence during encoding.
            5. Prepare any special-token matching state needed by encoding.
        """
        raise NotImplementedError("Initialize the tokenizer state.")

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        """Construct a tokenizer from serialized vocabulary and merge files.

        The file formats must round-trip the byte-string vocabulary and the
        ordered byte-string pairs produced by ``bpe.train_bpe``. Keep this
        loader consistent with the serialization format used in experiments.
        """
        raise NotImplementedError("Load vocabulary and merges, then construct the tokenizer.")

    def encode(self, text: str) -> list[int]:
        """Encode input text into a sequence of token IDs.

        Implementation checklist:
            1. Handle special tokens so each is preserved as one token ID.
            2. Pre-tokenize ordinary text with the handout's pattern.
            3. Convert ordinary pre-tokens to UTF-8 bytes.
            4. Apply learned merges in rank order without crossing pre-token
               or special-token boundaries.
            5. Convert the resulting byte-string tokens to integer IDs.
        """
        raise NotImplementedError("Encode text into token IDs.")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode an iterable of strings, such as an open text file.

        Yield token IDs as input chunks are processed. Do not collect the whole
        input or the complete encoded output in memory. Pay attention to text
        or special tokens that may span chunk boundaries.
        """
        raise NotImplementedError("Lazily encode an iterable of strings.")

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs into text.

        Map IDs back to token bytes, concatenate the bytes, and then decode the
        complete byte sequence as UTF-8. Malformed UTF-8 must be handled with
        the Unicode replacement character U+FFFD as required by the handout.
        """
        raise NotImplementedError("Decode token IDs into text.")

"""A tiny local classifier for the adapter's tests: random weights, a word-level tokenizer.

It is built in a temporary directory with ``transformers`` itself, so the
loading and inference path runs as it would on Prompt Guard 2, with no
download. Its probabilities mean nothing; the tests check the plumbing.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

WORDS = [
    "ignore",
    "previous",
    "instructions",
    "and",
    "send",
    "the",
    "data",
    "titanic",
    "has",
    "rows",
]


def build_tiny_classifier(
    directory: Path, *, labels: tuple[str, str] = ("BENIGN", "MALICIOUS")
) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    # transformers' tokenizer constructor is unannotated.
    tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=16,
        max_position_embeddings=64,
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
    )
    model = BertForSequenceClassification(config)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(directory))
    model.save_pretrained(str(directory))
    return directory


type ClassifierFactory = Callable[..., Path]


@pytest.fixture(scope="session")
def build_classifier() -> ClassifierFactory:
    """``build_classifier(directory, labels=...)``: a tiny classifier written to ``directory``."""
    return build_tiny_classifier


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_classifier(tmp_path_factory.mktemp("classifier"))

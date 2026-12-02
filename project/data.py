"""Loading the dataset, building/loading tokenizers, turning text into padded id arrays."""
import os
import config

os.environ["HF_HOME"] = config.EXT_CACHE
os.environ["HF_HUB_CACHE"] = f"{config.EXT_CACHE}/hub"
os.environ["HF_DATASETS_CACHE"] = f"{config.EXT_CACHE}/datasets"

import numpy as np
import tensorflow as tf
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import WordPiece
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
_BASE = ("https://huggingface.co/datasets/IWSLT/iwslt2017/resolve/"
         "5820204fa85e120034eded409bb942bdf7ebe221/iwslt2017-en-fr/")


def load_splits():
    """Returns {"train": ..., "validation": ..., "test": ...} (Hugging Face datasets)."""
    return load_dataset(
        "parquet",
        data_files={
            "train": _BASE + "iwslt2017-train.parquet",
            "validation": _BASE + "iwslt2017-validation.parquet",
            "test": _BASE + "iwslt2017-test.parquet",
        },
        cache_dir=f"{config.EXT_CACHE}/datasets",
    )


def _train_tokenizer(texts):
    tok = Tokenizer(
        BPE(
            unk_token="[UNK]",
            continuing_subword_prefix="##"
        )
    )

    tok.pre_tokenizer = Whitespace()
    tok.decoder = WordPiece(prefix="##")

    trainer = BpeTrainer(
        vocab_size=config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##"
    )

    tok.train_from_iterator(texts, trainer=trainer)

    return tok


def get_tokenizers(train_split=None):
    """Loads saved tokenizers; if none exist yet, trains them on train_split and saves them.
    Saving means every later run (train, plot, test) uses exactly the same tokenizers."""
    en_path, fr_path = config.path("english_tokenizer.json"), config.path("french_tokenizer.json")

    if os.path.exists(en_path) and os.path.exists(fr_path):
        return Tokenizer.from_file(en_path), Tokenizer.from_file(fr_path)

    if train_split is None:
        raise FileNotFoundError("No saved tokenizers yet. Run train.py first.")

    pairs = train_split["translation"]
    en_tok = _train_tokenizer(p["en"] for p in pairs)
    fr_tok = _train_tokenizer(p["fr"] for p in pairs)
    fr_tok.post_processor = TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[("[BOS]", fr_tok.token_to_id("[BOS]")),
                        ("[EOS]", fr_tok.token_to_id("[EOS]"))],
    )
    en_tok.save(en_path)
    fr_tok.save(fr_path)
    return en_tok, fr_tok


def encode_split(split, en_tok, fr_tok):
    """Tokenizes + pads a whole split ONCE (much faster than doing it every batch).
    Returns dict of int32 arrays: en, fr_in (decoder input), fr_tar (decoder target)."""
    pairs = split["translation"]
    en_ids = [e.ids for e in en_tok.encode_batch([p["en"] for p in pairs])]
    fr_ids = [e.ids for e in fr_tok.encode_batch([p["fr"] for p in pairs])]

    def pad(seqs, pad_id):
        return tf.keras.utils.pad_sequences(
            seqs, maxlen=config.MAX_LEN, padding="post", truncating="post", value=pad_id
        ).astype(np.int32)

    en_pad, fr_pad = en_tok.token_to_id("[PAD]"), fr_tok.token_to_id("[PAD]")
    return {
        "en": pad(en_ids, en_pad),
        "fr_in": pad([x[:-1] for x in fr_ids], fr_pad),   # BOS ... (no EOS)
        "fr_tar": pad([x[1:] for x in fr_ids], fr_pad),   # ... EOS (no BOS)
    }


def get_batch(data, idx):
    return (tf.constant(data["en"][idx]),
            tf.constant(data["fr_in"][idx]),
            tf.constant(data["fr_tar"][idx]))

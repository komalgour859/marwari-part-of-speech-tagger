"""
data_utils.py
Data loading, tag projection, and Dataset for Marwari POS tagger.
Identical approach to Dhundhari — positional alignment tag projection.
"""

import random
import logging
from pathlib import Path
from typing import List, Tuple, Dict

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from config import TAG2ID, PAD_TAG, MAX_SEQ_LEN, MAX_PROJ_PAIRS, MAX_LEN_RATIO, SEED

log = logging.getLogger(__name__)


def parse_tagged_file(path: Path) -> List[List[Tuple[str, str]]]:
    """Parse word|TAG file. Returns list of [(word, tag), ...] sentences."""
    sentences = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tokens = []
        for token in line.split():
            parts = token.rsplit("|", 1)
            if len(parts) != 2:
                continue
            word, tag = parts[0].strip(), parts[1].strip()
            if not word:
                continue
            if tag not in TAG2ID:
                tag = "NN"
            tokens.append((word, tag))
        if tokens:
            sentences.append(tokens)
    log.info(f"Loaded {len(sentences)} tagged sentences from {Path(path).name}")
    return sentences


def parse_raw_file(path: Path) -> List[List[str]]:
    """Parse plain-text file — one sentence per line."""
    sentences = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        words = line.strip().split()
        if words:
            sentences.append(words)
    log.info(f"Loaded {len(sentences)} raw sentences from {Path(path).name}")
    return sentences


def project_tags(
    hindi_tagged: List[List[Tuple[str, str]]],
    marwari_raw:  List[List[str]],
    max_pairs:    int   = MAX_PROJ_PAIRS,
    max_ratio:    float = MAX_LEN_RATIO,
) -> List[List[Tuple[str, str]]]:
    """
    Transfer Hindi POS tags to Marwari using positional alignment.
    Same technique as Dhundhari — works well because Hindi and Marwari
    share script, grammar, and ~75% vocabulary.
    """
    projected = []
    skipped   = 0
    pairs     = list(zip(hindi_tagged[:max_pairs], marwari_raw[:max_pairs]))
    random.seed(SEED)
    random.shuffle(pairs)

    for hi_sent, mw_words in pairs:
        if len(projected) >= max_pairs:
            break
        hi_tags = [t for _, t in hi_sent]
        n_hi, n_mw = len(hi_tags), len(mw_words)
        if n_hi == 0 or n_mw == 0:
            skipped += 1
            continue
        if max(n_hi, n_mw) / min(n_hi, n_mw) > max_ratio:
            skipped += 1
            continue
        if n_hi == n_mw:
            projected.append(list(zip(mw_words, hi_tags)))
        else:
            tagged = []
            for i, word in enumerate(mw_words):
                hi_idx = min(round(i * n_hi / n_mw), n_hi - 1)
                tagged.append((word, hi_tags[hi_idx]))
            projected.append(tagged)

    log.info(
        f"Tag projection: {len(projected)} Marwari pairs created, "
        f"{skipped} skipped (ratio > {max_ratio})"
    )
    return projected


def align_labels(
    tokenizer: PreTrainedTokenizerBase,
    words:     List[str],
    tags:      List[str],
    max_len:   int = MAX_SEQ_LEN,
) -> Dict[str, torch.Tensor]:
    """Tokenise sentence and align word-level tags to subword tokens."""
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        max_length=max_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    word_ids  = encoding.word_ids(batch_index=0)
    label_ids = []
    prev_wid  = None
    for wid in word_ids:
        if wid is None:
            label_ids.append(PAD_TAG)
        elif wid != prev_wid:
            tag = tags[wid] if wid < len(tags) else "NN"
            label_ids.append(TAG2ID.get(tag, TAG2ID["NN"]))
        else:
            label_ids.append(PAD_TAG)
        prev_wid = wid

    tti = encoding.get("token_type_ids",
                       torch.zeros(1, max_len, dtype=torch.long))
    return {
        "input_ids":      encoding["input_ids"].squeeze(0),
        "attention_mask": encoding["attention_mask"].squeeze(0),
        "token_type_ids": tti.squeeze(0),
        "labels":         torch.tensor(label_ids, dtype=torch.long),
    }


class POSDataset(Dataset):
    def __init__(self, sentences, tokenizer, max_len=MAX_SEQ_LEN):
        self.samples = []
        for sent in sentences:
            if not sent:
                continue
            words = [w for w, _ in sent]
            tags  = [t for _, t in sent]
            self.samples.append(align_labels(tokenizer, words, tags, max_len))
        log.info(f"POSDataset: {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def split_data(sentences, train_ratio=0.85, seed=SEED):
    data = sentences.copy()
    random.seed(seed)
    random.shuffle(data)
    n = int(len(data) * train_ratio)
    return data[:n], data[n:]


def kfold_split(sentences, k=5, seed=SEED):
    data = sentences.copy()
    random.seed(seed)
    random.shuffle(data)
    fold_size = len(data) // k
    folds = [data[i * fold_size:(i + 1) * fold_size] for i in range(k)]
    return [
        ([s for j, fold in enumerate(folds) if j != i for s in fold], folds[i])
        for i in range(k)
    ]

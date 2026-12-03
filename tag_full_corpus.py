"""
tag_full_corpus.py
Tag the entire Marwari parallel corpus (train.mw) and save word|TAG output.

Output
------
output/marwari_tagged_full.txt       — word|TAG format, one sentence per line
output/marwari_tagged_full.tsv       — sentence_id TAB word TAB tag
output/marwari_tagged_full_stats.json — tag distribution stats

Usage
-----
    python tag_full_corpus.py
    python tag_full_corpus.py --batch_size 64
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from config import (
    TRAIN_MW, OUTPUT_DIR, PHASE2_CKPT,
    MODEL_NAME, HF_TOKEN,
    NUM_TAGS, ID2TAG, TAG2ID, MAX_SEQ_LEN, PAD_TAG,
)
from model import MuRILCRFTagger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


class RawSentenceDataset(Dataset):
    def __init__(self, sentences, tokenizer, max_len=MAX_SEQ_LEN):
        self.encodings  = []
        self.word_lists = []
        for words in sentences:
            if not words:
                continue
            enc = tokenizer(
                words,
                is_split_into_words=True,
                max_length=max_len,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            self.encodings.append({
                "input_ids":      enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "token_type_ids": enc.get(
                    "token_type_ids",
                    torch.zeros(1, max_len, dtype=torch.long)
                ).squeeze(0),
                "word_ids":       enc.word_ids(batch_index=0),
            })
            self.word_lists.append(words)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx], self.word_lists[idx]


def collate_fn(batch):
    encodings, word_lists = zip(*batch)
    return {
        "input_ids":      torch.stack([e["input_ids"]      for e in encodings]),
        "attention_mask": torch.stack([e["attention_mask"] for e in encodings]),
        "token_type_ids": torch.stack([e["token_type_ids"] for e in encodings]),
        "word_ids":       [e["word_ids"] for e in encodings],
    }, list(word_lists)


def decode_batch(decoded_seqs, word_ids_batch, word_lists):
    results = []
    for pred_seq, word_ids, words in zip(decoded_seqs, word_ids_batch, word_lists):
        tagged, seen = [], set()
        for j, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            if wid >= len(words):
                break
            seen.add(wid)
            tag_id = pred_seq[j] if j < len(pred_seq) else TAG2ID["NN"]
            tagged.append((words[wid], ID2TAG.get(tag_id, "NN")))
        results.append(tagged)
    return results


def tag_full_corpus(ckpt_path, batch_size=32):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    model     = MuRILCRFTagger(NUM_TAGS).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    log.info("Model loaded.")

    raw_lines = Path(TRAIN_MW).read_text(encoding="utf-8").splitlines()
    sentences = [line.strip().split() for line in raw_lines if line.strip()]
    total     = len(sentences)
    log.info(f"Total Marwari sentences to tag: {total:,}")

    dataset = RawSentenceDataset(sentences, tokenizer)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         collate_fn=collate_fn, num_workers=0,
                         pin_memory=(device.type == "cuda"))

    out_txt     = OUTPUT_DIR / "marwari_tagged_full.txt"
    out_tsv     = OUTPUT_DIR / "marwari_tagged_full.tsv"
    tag_counter = Counter()
    t_start     = time.time()

    with (
        open(out_txt, "w", encoding="utf-8") as f_txt,
        open(out_tsv, "w", encoding="utf-8") as f_tsv,
        torch.no_grad(),
    ):
        f_tsv.write("sentence_id\tword\ttag\n")
        sent_idx = 0

        for batch_idx, (batch, word_lists) in enumerate(loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            word_ids_batch = batch["word_ids"]

            decoded      = model(input_ids, attention_mask, token_type_ids)
            tagged_batch = decode_batch(decoded, word_ids_batch, word_lists)

            for tagged in tagged_batch:
                f_txt.write(" ".join(f"{w}|{t}" for w, t in tagged) + "\n")
                for word, tag in tagged:
                    f_tsv.write(f"{sent_idx}\t{word}\t{tag}\n")
                    tag_counter[tag] += 1
                sent_idx += 1

            if (batch_idx + 1) * batch_size % 1000 < batch_size:
                done    = min((batch_idx + 1) * batch_size, total)
                elapsed = time.time() - t_start
                rate    = done / elapsed
                eta     = (total - done) / rate if rate > 0 else 0
                log.info(
                    f"  {done:>6,}/{total:,}  ({100*done/total:.1f}%)"
                    f"  speed={rate:.0f} sent/s  ETA={eta/60:.1f} min"
                )

    elapsed      = time.time() - t_start
    total_tokens = sum(tag_counter.values())
    log.info(f"Done in {elapsed/60:.1f} min  →  {out_txt}")

    stats = {
        "total_sentences": sent_idx,
        "total_tokens":    total_tokens,
        "tag_distribution": {
            tag: {"count": cnt, "percent": round(100 * cnt / total_tokens, 2)}
            for tag, cnt in sorted(tag_counter.items(), key=lambda x: -x[1])
        },
    }
    stats_path = OUTPUT_DIR / "marwari_tagged_full_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"Stats → {stats_path}")

    log.info(f"\n{'TAG':<8} {'COUNT':>8}  {'%':>6}")
    for tag, cnt in sorted(tag_counter.items(), key=lambda x: -x[1]):
        log.info(f"{tag:<8} {cnt:>8,}  {100*cnt/total_tokens:>5.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Tag entire Marwari corpus")
    parser.add_argument("--ckpt",       default=str(PHASE2_CKPT))
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        log.error(f"Checkpoint not found: {ckpt}. Run train.py first.")
        sys.exit(1)
    tag_full_corpus(ckpt, args.batch_size)


if __name__ == "__main__":
    main()

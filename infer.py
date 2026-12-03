"""
infer.py
Inference module for the Marwari POS tagger.

Usage
-----
    python infer.py --sentence "म्हारो देश राजस्थान छै"
    python infer.py --input raw.txt --output tagged.txt
    python infer.py --ckpt output/muril_crf_marwari_phase2_best.pt --sentence "..."
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoTokenizer

from config import (
    MODEL_NAME, HF_TOKEN, PHASE2_CKPT,
    TAG2ID, ID2TAG, NUM_TAGS, MAX_SEQ_LEN, PAD_TAG,
)
from model import MuRILCRFTagger

log = logging.getLogger(__name__)


class MarwariTagger:
    """
    Ready-to-use Marwari POS tagger.

    Example
    -------
    >>> tagger = MarwariTagger("output/muril_crf_marwari_phase2_best.pt")
    >>> result = tagger.tag("म्हारो देश राजस्थान छै")
    >>> for word, tag in result:
    ...     print(f"{word:20s}  {tag}")
    """

    def __init__(self, ckpt_path=PHASE2_CKPT, device="auto"):
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\nRun train.py first."
            )
        self._device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else torch.device(device)
        )
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        self._model     = MuRILCRFTagger(NUM_TAGS).to(self._device)
        self._model.load_state_dict(torch.load(ckpt_path, map_location=self._device))
        self._model.eval()
        log.info("MarwariTagger ready.")

    @torch.no_grad()
    def tag(self, sentence: str) -> List[Tuple[str, str]]:
        words    = sentence.strip().split()
        if not words:
            return []
        encoding = self._tokenizer(
            words,
            is_split_into_words=True,
            max_length=MAX_SEQ_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = encoding["input_ids"].to(self._device)
        attention_mask = encoding["attention_mask"].to(self._device)
        tti            = encoding.get(
            "token_type_ids", torch.zeros_like(input_ids)
        ).to(self._device)

        decoded  = self._model(input_ids, attention_mask, tti)
        word_ids = encoding.word_ids(batch_index=0)
        pred_seq = decoded[0]

        result, seen = [], set()
        for j, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            if wid >= len(words):
                break
            seen.add(wid)
            tag_id = pred_seq[j] if j < len(pred_seq) else TAG2ID["NN"]
            result.append((words[wid], ID2TAG.get(tag_id, "NN")))
        return result

    def tag_file(self, input_path, output_path) -> int:
        lines     = Path(input_path).read_text(encoding="utf-8").splitlines()
        out_lines = []
        n_tagged  = 0
        for line in lines:
            stripped = line.strip()
            if not stripped:
                out_lines.append("")
                continue
            tagged = self.tag(stripped)
            out_lines.append(" ".join(f"{w}|{t}" for w, t in tagged))
            n_tagged += 1
        Path(output_path).write_text("\n".join(out_lines), encoding="utf-8")
        log.info(f"Tagged {n_tagged} sentences → {output_path}")
        return n_tagged

    @staticmethod
    def pretty_print(tagged: List[Tuple[str, str]], width: int = 22) -> str:
        lines = [f"{'WORD':<{width}}  TAG", "-" * (width + 6)]
        for word, tag in tagged:
            lines.append(f"{word:<{width}}  {tag}")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Marwari POS tagger inference")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sentence", type=str)
    group.add_argument("--input",    type=str)
    parser.add_argument("--output", type=str)
    parser.add_argument("--ckpt",   type=str, default=str(PHASE2_CKPT))
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-8s  %(message)s")

    tagger = MarwariTagger(ckpt_path=args.ckpt, device=args.device)

    if args.sentence:
        tagged = tagger.tag(args.sentence)
        print(tagger.pretty_print(tagged))
    else:
        if not args.output:
            print("--output required with --input", file=sys.stderr)
            sys.exit(1)
        n = tagger.tag_file(args.input, args.output)
        print(f"Done. Tagged {n} sentences.")


if __name__ == "__main__":
    main()

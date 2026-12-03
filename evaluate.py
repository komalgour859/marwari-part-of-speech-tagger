"""
evaluate.py
Full evaluation for the Marwari POS tagger.
Includes per-tag F1, 5-fold CV, and optional confusion matrix.

Usage
-----
    python evaluate.py                  # hold-out evaluation
    python evaluate.py --cv             # 5-fold cross-validation
    python evaluate.py --plot           # save confusion matrix PNG
    python evaluate.py --ckpt output/muril_crf_marwari_phase2_best.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import (
    GOLD_FILE, OUTPUT_DIR, PHASE2_CKPT,
    HF_TOKEN, MODEL_NAME,
    BATCH_SIZE_P2, CV_FOLDS, NUM_TAGS,
    ID2TAG, PAD_TAG, SEED, NUM_WORKERS,
)
from data_utils import parse_tagged_file, kfold_split, split_data, POSDataset
from model import MuRILCRFTagger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction collection
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_gold, all_pred = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"]
        decoded        = model(input_ids, attention_mask, token_type_ids)

        for i, pred_seq in enumerate(decoded):
            gold_tags, pred_tags = [], []
            for j, label_id in enumerate(labels[i].tolist()):
                if label_id == PAD_TAG:
                    continue
                gold_tags.append(ID2TAG.get(label_id, "NN"))
                pred_tag_id = pred_seq[j] if j < len(pred_seq) else 0
                pred_tags.append(ID2TAG.get(pred_tag_id, "NN"))
            if gold_tags:
                all_gold.append(gold_tags)
                all_pred.append(pred_tags)

    return all_gold, all_pred


def _flatten(sequences):
    return [tag for seq in sequences for tag in seq]


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(model, loader, device):
    from sklearn.metrics import f1_score, accuracy_score
    gold, pred = collect_predictions(model, loader, device)
    gf, pf     = _flatten(gold), _flatten(pred)
    return {
        "weighted_f1": f1_score(gf, pf, average="weighted", zero_division=0),
        "macro_f1":    f1_score(gf, pf, average="macro",    zero_division=0),
        "accuracy":    accuracy_score(gf, pf),
    }


def full_evaluation(model, loader, device, title="Evaluation"):
    from sklearn.metrics import (
        classification_report, f1_score, accuracy_score,
        precision_recall_fscore_support,
    )
    gold, pred = collect_predictions(model, loader, device)
    gf, pf     = _flatten(gold), _flatten(pred)

    report_str  = classification_report(gf, pf, zero_division=0, digits=4)
    weighted_f1 = f1_score(gf, pf, average="weighted", zero_division=0)
    macro_f1    = f1_score(gf, pf, average="macro",    zero_division=0)
    accuracy    = accuracy_score(gf, pf)

    log.info(f"\n{'='*60}\n{title}\n{'='*60}")
    log.info(f"Token accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    log.info(f"Weighted F1    : {weighted_f1:.4f}")
    log.info(f"Macro F1       : {macro_f1:.4f}")
    log.info(f"\nPer-tag report:\n{report_str}")

    labels_present = sorted(set(gf))
    prec, rec, f1, sup = precision_recall_fscore_support(
        gf, pf, labels=labels_present, zero_division=0
    )
    per_tag = {
        tag: {"precision": round(float(p), 4), "recall": round(float(r), 4),
              "f1": round(float(f), 4), "support": int(s)}
        for tag, p, r, f, s in zip(labels_present, prec, rec, f1, sup)
    }
    return {
        "accuracy":    round(accuracy,    4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1":    round(macro_f1,    4),
        "per_tag":     per_tag,
        "report_str":  report_str,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5-fold CV
# ─────────────────────────────────────────────────────────────────────────────

def run_kfold_cv(gold_sentences, tokenizer, device, k=CV_FOLDS):
    phase1_ckpt = OUTPUT_DIR / "muril_crf_marwari_phase1.pt"
    if not phase1_ckpt.exists():
        log.error("Phase 1 checkpoint missing. Run train.py first.")
        sys.exit(1)

    folds        = kfold_split(gold_sentences, k=k)
    fold_results = []

    for fold_idx, (train_sents, val_sents) in enumerate(folds):
        log.info(f"\n{'─'*50}\nFOLD {fold_idx+1}/{k}  train={len(train_sents)}  val={len(val_sents)}\n{'─'*50}")

        train_ds = POSDataset(train_sents, tokenizer)
        val_ds   = POSDataset(val_sents,   tokenizer)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE_P2, shuffle=True,  num_workers=NUM_WORKERS)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE_P2, shuffle=False, num_workers=NUM_WORKERS)

        model = MuRILCRFTagger(NUM_TAGS).to(device)
        model.load_state_dict(torch.load(phase1_ckpt, map_location=device))
        model.freeze_bottom_layers(8)

        from config import PHASE2_EPOCHS, PHASE2_LR, PATIENCE
        from train import train_one_epoch, build_optimizer_scheduler

        total_steps          = len(train_loader) * PHASE2_EPOCHS
        optimizer, scheduler = build_optimizer_scheduler(model, PHASE2_LR, total_steps)
        best_f1, best_state  = 0.0, None
        patience_counter     = 0

        for epoch in range(1, PHASE2_EPOCHS + 1):
            loss    = train_one_epoch(model, train_loader, optimizer, scheduler, device)
            metrics = compute_metrics(model, val_loader, device)
            f1      = metrics["weighted_f1"]
            log.info(f"  Epoch {epoch:02d}  loss={loss:.4f}  val_F1={f1:.4f}")
            if f1 > best_f1:
                best_f1          = f1
                best_state       = {k2: v.cpu().clone() for k2, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    log.info(f"  Early stopping at epoch {epoch}")
                    break

        model.load_state_dict(best_state)
        result = full_evaluation(model, val_loader, device, title=f"Fold {fold_idx+1}")
        fold_results.append({
            "fold": fold_idx + 1,
            "weighted_f1": result["weighted_f1"],
            "macro_f1":    result["macro_f1"],
            "accuracy":    result["accuracy"],
        })

    wf1s    = [r["weighted_f1"] for r in fold_results]
    mf1s    = [r["macro_f1"]    for r in fold_results]
    accs    = [r["accuracy"]    for r in fold_results]
    summary = {
        "folds":       fold_results,
        "weighted_f1": {"mean": round(float(np.mean(wf1s)), 4), "std": round(float(np.std(wf1s)), 4)},
        "macro_f1":    {"mean": round(float(np.mean(mf1s)), 4), "std": round(float(np.std(mf1s)), 4)},
        "accuracy":    {"mean": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4)},
    }
    log.info(f"\n{'='*60}\n{k}-FOLD CV RESULTS\n{'='*60}")
    log.info(f"Weighted F1 : {summary['weighted_f1']['mean']:.4f} ± {summary['weighted_f1']['std']:.4f}")
    log.info(f"Macro F1    : {summary['macro_f1']['mean']:.4f} ± {summary['macro_f1']['std']:.4f}")
    log.info(f"Accuracy    : {summary['accuracy']['mean']:.4f} ± {summary['accuracy']['std']:.4f}")
    return summary


def plot_confusion_matrix(gold_flat, pred_flat, save_path):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
    except ImportError:
        log.warning("matplotlib not installed — skipping confusion matrix")
        return
    labels = sorted(set(gold_flat + pred_flat))
    cm     = confusion_matrix(gold_flat, pred_flat, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
    ax.set_title("Marwari POS — Normalised Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    log.info(f"Confusion matrix → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Marwari POS tagger evaluation")
    parser.add_argument("--ckpt", default=str(PHASE2_CKPT))
    parser.add_argument("--cv",   action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    gold_sents = parse_tagged_file(GOLD_FILE)

    if args.cv:
        summary  = run_kfold_cv(gold_sents, tokenizer, device)
        out_path = OUTPUT_DIR / "marwari_cv_results.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info(f"CV results → {out_path}")
    else:
        ckpt = Path(args.ckpt)
        if not ckpt.exists():
            log.error(f"Checkpoint not found: {ckpt}")
            sys.exit(1)
        model = MuRILCRFTagger(NUM_TAGS).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))

        _, val_sents = split_data(gold_sents, train_ratio=0.85)
        val_ds       = POSDataset(val_sents, tokenizer)
        val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE_P2, shuffle=False, num_workers=NUM_WORKERS)

        result     = full_evaluation(model, val_loader, device, title="Marwari POS — Final Evaluation")
        report_path = OUTPUT_DIR / "marwari_eval_report.json"
        report_path.write_text(
            json.dumps({k: v for k, v in result.items() if k != "report_str"},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info(f"Report → {report_path}")

        if args.plot:
            gold_f, pred_f = collect_predictions(model, val_loader, device)
            plot_confusion_matrix(
                _flatten(gold_f), _flatten(pred_f),
                OUTPUT_DIR / "marwari_confusion_matrix.png",
            )


if __name__ == "__main__":
    main()

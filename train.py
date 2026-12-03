"""
train.py
Two-phase training for the Marwari POS tagger.

Phase 1 — Hindi POS + projected Marwari (~75k sentences)
Phase 2 — Gold Marwari fine-tuning (when gold data is available)

Usage
-----
    python train.py                  # full pipeline
    python train.py --phase 1        # Phase 1 only
    python train.py --phase 2        # Phase 2 only
    python train.py --skip_phase1    # jump to Phase 2
"""

import argparse
import json
import logging
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from config import (
    GOLD_FILE, HINDI_POS, TRAIN_MW,
    OUTPUT_DIR, PHASE1_CKPT, PHASE2_CKPT, LABEL_MAP,
    HF_TOKEN, MODEL_NAME,
    BATCH_SIZE_P1, BATCH_SIZE_P2,
    PHASE1_EPOCHS, PHASE2_EPOCHS,
    PHASE1_LR, PHASE2_LR,
    WARMUP_RATIO, WEIGHT_DECAY, GRAD_CLIP,
    PATIENCE, FREEZE_LAYERS,
    MAX_PROJ_PAIRS, NUM_TAGS, TAG2ID, ID2TAG,
    SEED, NUM_WORKERS,
)
from data_utils import (
    parse_tagged_file, parse_raw_file,
    project_tags, split_data, POSDataset,
)
from model import MuRILCRFTagger

# Create output dir BEFORE logging so FileHandler can open train.log
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_DIR / "marwari_train.log", mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(loader, 1):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"].to(device)
        optimizer.zero_grad()
        loss = model(input_ids, attention_mask, token_type_ids, labels=labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        if step % 200 == 0:
            log.info(f"    step {step}/{len(loader)}  loss={loss.item():.4f}")
    return total_loss / len(loader)


def build_optimizer_scheduler(model, lr, num_steps):
    no_decay = {"bias", "LayerNorm.weight"}
    params = [
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(num_steps * WARMUP_RATIO),
        num_training_steps=num_steps,
    )
    return optimizer, scheduler


@torch.no_grad()
def quick_eval(model, loader, device):
    from sklearn.metrics import f1_score
    model.eval()
    gold_flat, pred_flat = [], []
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["labels"]
        decoded        = model(input_ids, attention_mask, token_type_ids)
        for i, pred_seq in enumerate(decoded):
            for j, label_id in enumerate(labels[i].tolist()):
                if label_id == -100:
                    continue
                gold_flat.append(ID2TAG.get(label_id, "NN"))
                pred_tag_id = pred_seq[j] if j < len(pred_seq) else 0
                pred_flat.append(ID2TAG.get(pred_tag_id, "NN"))
    return f1_score(gold_flat, pred_flat, average="weighted", zero_division=0)


# ── Phase 1 ───────────────────────────────────────────────────────────────────

def run_phase1(model, tokenizer, device):
    log.info("=" * 60)
    log.info("PHASE 1  —  Hindi POS + projected Marwari")
    log.info("=" * 60)

    hindi_sents  = parse_tagged_file(HINDI_POS)
    marwari_raw  = parse_raw_file(TRAIN_MW)
    projected    = project_tags(hindi_sents, marwari_raw, max_pairs=MAX_PROJ_PAIRS)

    all_data = hindi_sents + projected
    random.shuffle(all_data)
    train_data, val_data = split_data(all_data, train_ratio=0.95)
    log.info(f"Phase 1 — train={len(train_data):,}  val={len(val_data):,}")

    train_loader = DataLoader(POSDataset(train_data, tokenizer), batch_size=BATCH_SIZE_P1,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(POSDataset(val_data, tokenizer),   batch_size=BATCH_SIZE_P1,
                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    total_steps          = len(train_loader) * PHASE1_EPOCHS
    optimizer, scheduler = build_optimizer_scheduler(model, PHASE1_LR, total_steps)
    best_f1, best_state  = 0.0, None

    for epoch in range(1, PHASE1_EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        f1   = quick_eval(model, val_loader, device)
        log.info(f"[P1] Epoch {epoch:02d}/{PHASE1_EPOCHS}  loss={loss:.4f}  val_F1={f1:.4f}")
        if f1 > best_f1:
            best_f1    = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    torch.save(best_state, PHASE1_CKPT)
    log.info(f"Phase 1 done.  Best F1={best_f1:.4f}  →  {PHASE1_CKPT}")
    model.load_state_dict(best_state)
    return model


# ── Phase 2 ───────────────────────────────────────────────────────────────────

def run_phase2(model, tokenizer, device):
    log.info("=" * 60)
    log.info("PHASE 2  —  Gold Marwari fine-tuning")
    log.info("=" * 60)

    gold_sents           = parse_tagged_file(GOLD_FILE)
    train_data, val_data = split_data(gold_sents, train_ratio=0.85)
    log.info(f"Phase 2 — train={len(train_data)}  val={len(val_data)}")

    train_loader = DataLoader(POSDataset(train_data, tokenizer), batch_size=BATCH_SIZE_P2,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(POSDataset(val_data, tokenizer),   batch_size=BATCH_SIZE_P2,
                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    model.freeze_bottom_layers(FREEZE_LAYERS)
    total_steps          = len(train_loader) * PHASE2_EPOCHS
    optimizer, scheduler = build_optimizer_scheduler(model, PHASE2_LR, total_steps)
    best_f1, best_state  = 0.0, None
    patience_counter     = 0

    for epoch in range(1, PHASE2_EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        f1   = quick_eval(model, val_loader, device)
        log.info(f"[P2] Epoch {epoch:02d}/{PHASE2_EPOCHS}  loss={loss:.4f}  val_F1={f1:.4f}")
        if f1 > best_f1:
            best_f1          = f1
            best_state       = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                log.info(f"Early stopping at epoch {epoch}")
                break

    torch.save(best_state, PHASE2_CKPT)
    log.info(f"Phase 2 done.  Best F1={best_f1:.4f}  →  {PHASE2_CKPT}")
    model.load_state_dict(best_state)
    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Marwari POS tagger training")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=None)
    parser.add_argument("--skip_phase1", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)

    # Save label map
    LABEL_MAP.write_text(
        json.dumps({"tag2id": TAG2ID, "id2tag": {str(k): v for k, v in ID2TAG.items()}},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    run_p1 = (args.phase in (None, 1)) and not args.skip_phase1
    run_p2 = args.phase in (None, 2) or args.skip_phase1

    if run_p1:
        model = MuRILCRFTagger(NUM_TAGS).to(device)
        model = run_phase1(model, tokenizer, device)
    elif run_p2:
        if not PHASE1_CKPT.exists():
            log.error(f"Phase 1 checkpoint not found: {PHASE1_CKPT}")
            sys.exit(1)
        model = MuRILCRFTagger(NUM_TAGS).to(device)
        model.load_state_dict(torch.load(PHASE1_CKPT, map_location=device))

    if run_p2:
        model = run_phase2(model, tokenizer, device)

    log.info("Training complete.")


if __name__ == "__main__":
    main()

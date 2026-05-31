"""
================================================================================
ATML NLP Project 2026 - Fine-tuned DistilBERT Regression
Target MSLE: ~5.0

Simple end-to-end: text → DistilBERT → log1p(damage)
No TF-IDF, no hand features, no two-stage pipeline.

Install deps first:
    pip install transformers sentencepiece
================================================================================
"""
import csv, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_PATH      = "/Users/apple/ATML_Project/clean_train.csv"
TEST_PATH       = "/Users/apple/ATML_Project/clean_test.csv"
SUBMISSION_PATH = "submission_bert.csv"
MODEL_SAVE_PATH = "best_bert_reg.pt"

#MODEL_NAME   = "distilbert-base-uncased" 
MODEL_NAME   = "roberta-base"
MAX_LEN      = 256
BATCH_SIZE   = 64         # T4 can handle 64 at FP16
GRAD_ACCUM   = 1          # effective batch = 64
EPOCHS       = 3
LR           = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC  = 0.06
VAL_SPLIT    = 0.10
RANDOM_STATE = 42

# ── Resume from checkpoint ──────────────────────────────────────────────────
# Set RESUME_FROM = "" to train from scratch.
# When resuming, EPOCHS and LR below override the values above.
RESUME_FROM  = "best_bert_reg.pt"   # path to saved checkpoint
EXTRA_EPOCHS = 3                     # how many additional epochs to run
RESUME_LR    = 5e-6                  # lower LR so we don't overwrite learned weights

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available()  else
    torch.device("cuda") if torch.cuda.is_available()           else
    torch.device("cpu")
)
print(f"Device: {DEVICE}")

# ─── DATA ─────────────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_col(rows, col, default=""):
    return [r.get(col, default) or default for r in rows]


def tokenize_all(texts, tokenizer, max_len, chunk=1024):
    """Pre-tokenize all texts once. Returns (input_ids, attention_mask) as numpy int32 arrays."""
    all_ids, all_mask = [], []
    for i in range(0, len(texts), chunk):
        enc = tokenizer(
            texts[i:i+chunk], truncation=True, padding="max_length",
            max_length=max_len, return_tensors="np"
        )
        all_ids.append(enc["input_ids"].astype(np.int32))
        all_mask.append(enc["attention_mask"].astype(np.int8))
        if (i // chunk) % 100 == 0:
            print(f"  tokenized {i+len(all_ids[-1]):,}/{len(texts):,}", end="\r")
    print()
    return np.concatenate(all_ids), np.concatenate(all_mask)


class TokenizedDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels=None):
        self.input_ids      = input_ids
        self.attention_mask = attention_mask
        self.labels         = labels if labels is not None else np.zeros(len(input_ids), dtype=np.float32)

    def __len__(self): return len(self.input_ids)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.input_ids[idx],      dtype=torch.long),
            torch.tensor(self.attention_mask[idx], dtype=torch.long),
            torch.tensor(self.labels[idx],          dtype=torch.float32),
        )


# ─── MODEL ────────────────────────────────────────────────────────────────────
class BERTRegressor(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden       = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head    = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None \
              else out.last_hidden_state[:, 0]
        cls = self.dropout(cls)
        return self.head(cls).squeeze(-1)


# ════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nLOAD DATA\n" + "="*60)

train_rows  = load_csv(TRAIN_PATH)
test_rows   = load_csv(TEST_PATH)
train_texts = get_col(train_rows, "combined_bert", "no data")
test_texts  = get_col(test_rows,  "combined_bert", "no data")
ids_test    = get_col(test_rows,  "id")

damage_raw = np.array([float(r["damage"] or 0) for r in train_rows])
y_log      = np.log1p(damage_raw).astype(np.float32)   # NO CAP

print(f"Train: {len(train_rows):,}  |  Test: {len(test_rows):,}")
print(f"Zero damage: {(damage_raw==0).mean():.1%}  |  Max: ${damage_raw.max():,.0f}")

tr_idx, va_idx = train_test_split(
    np.arange(len(train_rows)), test_size=VAL_SPLIT,
    random_state=RANDOM_STATE, stratify=(damage_raw > 0).astype(int)
)
print(f"Train split: {len(tr_idx):,}  |  Val split: {len(va_idx):,}")

# ════════════════════════════════════════════════════════════════════════════
# DATASETS + LOADERS
# ════════════════════════════════════════════════════════════════════════════
print("\nLoading tokenizer and pre-tokenizing all texts (done once)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("  Tokenizing train...")
tr_ids, tr_mask = tokenize_all([train_texts[i] for i in tr_idx], tokenizer, MAX_LEN)
print("  Tokenizing val...")
va_ids, va_mask = tokenize_all([train_texts[i] for i in va_idx], tokenizer, MAX_LEN)
print("  Tokenizing test...")
te_ids, te_mask = tokenize_all(test_texts, tokenizer, MAX_LEN)

pin = (DEVICE.type == "cuda")
tr_loader = DataLoader(TokenizedDataset(tr_ids, tr_mask, y_log[tr_idx]),
                       batch_size=BATCH_SIZE,   shuffle=True,  num_workers=2, pin_memory=pin)
va_loader = DataLoader(TokenizedDataset(va_ids, va_mask, y_log[va_idx]),
                       batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)
te_loader = DataLoader(TokenizedDataset(te_ids, te_mask),
                       batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)

# ════════════════════════════════════════════════════════════════════════════
# MODEL + OPTIMIZER + SCHEDULER
# ════════════════════════════════════════════════════════════════════════════
print(f"\nLoading {MODEL_NAME}...")
model = BERTRegressor(MODEL_NAME).to(DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

if RESUME_FROM and os.path.exists(RESUME_FROM):
    model.load_state_dict(torch.load(RESUME_FROM, map_location=DEVICE))
    EPOCHS = EXTRA_EPOCHS
    LR     = RESUME_LR
    print(f"Resumed from {RESUME_FROM} — {EXTRA_EPOCHS} more epochs at LR={RESUME_LR}")
else:
    print("Training from scratch.")

optimizer     = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps   = (len(tr_loader) // GRAD_ACCUM) * EPOCHS
warmup_steps  = int(total_steps * WARMUP_FRAC)
scheduler     = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
criterion     = nn.MSELoss()

print(f"Steps/epoch (effective): {len(tr_loader)//GRAD_ACCUM:,}  |  Total: {total_steps:,}")
print(f"Warmup: {warmup_steps}  |  LR: {LR}  |  Epochs: {EPOCHS}")

# ════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nTRAINING\n" + "="*60)

best_val_msle = float("inf")
# Mixed precision: ~3x faster on T4/A100 Tensor Cores; no-op on MPS/CPU
use_amp = (DEVICE.type == "cuda")
scaler  = torch.amp.GradScaler("cuda") if use_amp else None

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss = 0.0
    optimizer.zero_grad()
    t0 = time.time()

    for step, (input_ids, attention_mask, labels) in enumerate(tr_loader, 1):
        input_ids      = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        labels         = labels.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            preds = model(input_ids, attention_mask)
            loss  = criterion(preds, labels) / GRAD_ACCUM

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        tr_loss += loss.item() * GRAD_ACCUM

        last_step = (step == len(tr_loader))
        if step % GRAD_ACCUM == 0 or last_step:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % 500 == 0:
            print(f"  ep{epoch} step {step:,}/{len(tr_loader):,}  "
                  f"loss={tr_loss/step:.4f}  {time.time()-t0:.0f}s")

    # ── Validation ──
    model.eval()
    va_preds = []
    with torch.no_grad():
        for input_ids, attention_mask, _ in va_loader:
            out = model(input_ids.to(DEVICE), attention_mask.to(DEVICE)).cpu().numpy()
            va_preds.extend(out)

    va_preds      = np.array(va_preds, dtype=np.float32)
    va_damage_pred = np.clip(np.expm1(np.clip(va_preds, 0, None)), 0, None)
    val_msle      = mean_squared_log_error(damage_raw[va_idx], va_damage_pred)

    print(f"\nEpoch {epoch}/{EPOCHS}  "
          f"train_loss={tr_loss/len(tr_loader):.4f}  "
          f"val_MSLE={val_msle:.5f}  "
          f"time={time.time()-t0:.0f}s")

    if val_msle < best_val_msle:
        best_val_msle = val_msle
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  --> Best model saved (MSLE={best_val_msle:.5f})")

print(f"\nBest val MSLE: {best_val_msle:.5f}")

# ════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nINFERENCE\n" + "="*60)

model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
model.eval()

te_preds = []
with torch.no_grad():
    for input_ids, attention_mask, _ in te_loader:
        out = model(input_ids.to(DEVICE), attention_mask.to(DEVICE)).cpu().numpy()
        te_preds.extend(out)

final = np.clip(np.expm1(np.clip(np.array(te_preds), 0, None)), 0, None)

with open(SUBMISSION_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "damage"])
    for id_, p in zip(ids_test, final):
        w.writerow([id_, p])

print(f"Rows  : {len(final):,}")
print(f"Zeros : {(final < 1.0).sum():,}  ({100*(final < 1.0).mean():.1f}%)")
print(f"Mean  : ${final.mean():,.2f}")
print(f"Max   : ${final.max():,.0f}")
print(f"Saved : {SUBMISSION_PATH}")

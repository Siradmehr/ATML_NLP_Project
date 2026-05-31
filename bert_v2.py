"""
================================================================================
ATML NLP Project 2026 - Improved BERT Regressor v2
Target: beat 6.63 from bert_model.py

Improvements over v1:
  1. Numeric features appended to pooled output before the head
       log_mentioned_damage, deaths, injuries, homes, mph, inches, feet,
       has_dollar_mention, regex_flag_historical — direct dollar signals that
       BERT tokenization may not parse reliably from raw text.
  2. Mean pooling (average all non-padding tokens) instead of CLS only
  3. Layer-wise learning rate decay (LLRD)
       Bottom encoder layers get LR * decay^N, top layers + head get full LR.
       Prevents over-writing general language representations.
  4. Multi-sample dropout (k=5 masks averaged at train time)
  5. Cosine schedule with warmup
  6. Deeper MLP head: Linear → LayerNorm → GELU → Dropout → Linear

Model: roberta-base (default) or microsoft/deberta-v3-base (better, same speed)
       Set MODEL_NAME below.
================================================================================
"""
import csv, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_PATH      = "/Users/apple/ATML_Project/clean_train.csv"
TEST_PATH       = "/Users/apple/ATML_Project/clean_test.csv"
# TRAIN_PATH    = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_train.csv"
# TEST_PATH     = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_test.csv"
SUBMISSION_PATH = "submission_bert_v2.csv"
MODEL_SAVE_PATH = "best_bert_v2.pt"

MODEL_NAME   = "roberta-base"
# MODEL_NAME = "microsoft/deberta-v3-base"   # better; needs: pip install sentencepiece

MAX_LEN      = 256
BATCH_SIZE   = 32      # reduce to 16 if OOM with deberta
GRAD_ACCUM   = 2       # effective batch = 64
EPOCHS       = 4
LR           = 1e-5    # DeBERTa-v3 needs lower LR than RoBERTa (2e-5 causes NaN)
LLRD_DECAY   = 0.9     # each encoder layer group gets LR * 0.9^depth
WEIGHT_DECAY = 0.01
WARMUP_FRAC  = 0.10    # longer warmup stabilises DeBERTa-v3 at low LR
VAL_SPLIT    = 0.10
RANDOM_STATE = 42
N_DROPOUT    = 5       # multi-sample dropout: average over this many masks

# Resume / fine-tune from existing checkpoint
RESUME_FROM  = ""      # e.g. "best_bert_reg.pt" to continue from v1
EXTRA_EPOCHS = 3
RESUME_LR    = 2e-6

NUM_FEAT_COLS = [
    "log_mentioned_damage", "has_dollar_mention", "regex_flag_historical",
    "mentioned_deaths", "mentioned_injuries", "mentioned_homes",
    "mentioned_mph", "mentioned_inches", "mentioned_feet"
]
N_NUM_FEATS = len(NUM_FEAT_COLS)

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

def extract_num(rows, cols):
    return np.array([[float(r.get(c, 0) or 0) for c in cols] for r in rows], dtype=np.float32)

def tokenize_all(texts, tokenizer, max_len, chunk=1024):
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
    def __init__(self, input_ids, attention_mask, num_feats, labels=None):
        self.input_ids      = input_ids
        self.attention_mask = attention_mask
        self.num_feats      = num_feats
        self.labels         = labels if labels is not None else np.zeros(len(input_ids), dtype=np.float32)

    def __len__(self): return len(self.input_ids)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.input_ids[idx],      dtype=torch.long),
            torch.tensor(self.attention_mask[idx], dtype=torch.long),
            torch.tensor(self.num_feats[idx],      dtype=torch.float32),
            torch.tensor(self.labels[idx],          dtype=torch.float32),
        )


# ─── MODEL ────────────────────────────────────────────────────────────────────
class BERTRegressorV2(nn.Module):
    """
    Mean pooling + numeric features + multi-sample dropout + 2-layer MLP head.
    """
    def __init__(self, model_name, n_num_feats, n_dropout=5):
        super().__init__()
        self.encoder   = AutoModel.from_pretrained(model_name)
        self.n_dropout = n_dropout
        hidden         = self.encoder.config.hidden_size
        self.dropouts  = nn.ModuleList([nn.Dropout(0.1) for _ in range(n_dropout)])

        # Head: (hidden + numeric) → LayerNorm → GELU → Dropout → 1
        head_in = hidden + n_num_feats
        self.head = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def _pool(self, last_hidden, attention_mask):
        # Mean pool over non-padding tokens
        mask = attention_mask.unsqueeze(-1).float()
        return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward(self, input_ids, attention_mask, num_feats):
        out          = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled       = self._pool(out.last_hidden_state, attention_mask)

        # Multi-sample dropout: average logits over N dropout masks
        logits = torch.stack(
            [self.head(torch.cat([d(pooled), num_feats], dim=-1)) for d in self.dropouts]
        ).mean(0)

        return logits.squeeze(-1)


# ─── LAYER-WISE LR DECAY ──────────────────────────────────────────────────────
def get_llrd_params(model, base_lr, decay=0.9, weight_decay=0.01):
    """
    Assigns a lower LR to earlier encoder layers and a higher LR to the head.
    Layer 0 (embeddings) gets  base_lr * decay^(N_layers)
    Layer N (top encoder)  gets  base_lr * decay^0 = base_lr
    Head                   gets  base_lr  (no decay)
    """
    no_decay = {"bias", "LayerNorm.weight", "layer_norm.weight"}

    # Collect encoder layer names — works for roberta / deberta
    encoder = model.encoder
    if hasattr(encoder.encoder, "layer"):
        layers = encoder.encoder.layer          # RoBERTa
    elif hasattr(encoder.encoder, "layers"):
        layers = encoder.encoder.layers         # DeBERTa
    else:
        layers = []
    n_layers = len(layers)

    param_groups = []

    # Embeddings (lowest LR)
    emb_lr = base_lr * (decay ** n_layers)
    for name, param in encoder.named_parameters():
        if "embeddings" in name and param.requires_grad:
            wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
            param_groups.append({"params": [param], "lr": emb_lr, "weight_decay": wd})

    # Encoder layers (LR increases toward top)
    for i, layer in enumerate(layers):
        layer_lr = base_lr * (decay ** (n_layers - 1 - i))
        for name, param in layer.named_parameters():
            if param.requires_grad:
                wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
                param_groups.append({"params": [param], "lr": layer_lr, "weight_decay": wd})

    # Head (full LR)
    for name, param in model.head.named_parameters():
        if param.requires_grad:
            wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
            param_groups.append({"params": [param], "lr": base_lr, "weight_decay": wd})

    return param_groups


# ════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nLOAD DATA\n" + "="*60)

train_rows  = load_csv(TRAIN_PATH)
test_rows   = load_csv(TEST_PATH)
train_texts = get_col(train_rows, "combined_bert", "no data")
test_texts  = get_col(test_rows,  "combined_bert", "no data")
ids_test    = get_col(test_rows,  "id")

train_num_raw = extract_num(train_rows, NUM_FEAT_COLS)
test_num_raw  = extract_num(test_rows,  NUM_FEAT_COLS)

# Normalize numeric features (mean/std from training set)
num_mean = train_num_raw.mean(axis=0)
num_std  = train_num_raw.std(axis=0) + 1e-8
train_num_norm = ((train_num_raw - num_mean) / num_std).astype(np.float32)
test_num_norm  = ((test_num_raw  - num_mean) / num_std).astype(np.float32)

damage_raw = np.array([float(r["damage"] or 0) for r in train_rows])
y_log      = np.log1p(damage_raw).astype(np.float32)   # no cap for BERT

print(f"Train: {len(train_rows):,}  |  Test: {len(test_rows):,}")
print(f"Zero damage: {(damage_raw==0).mean():.1%}  |  Max: ${damage_raw.max():,.0f}")

tr_idx, va_idx = train_test_split(
    np.arange(len(train_rows)), test_size=VAL_SPLIT,
    random_state=RANDOM_STATE, stratify=(damage_raw > 0).astype(int)
)
print(f"Train split: {len(tr_idx):,}  |  Val split: {len(va_idx):,}")

# ════════════════════════════════════════════════════════════════════════════
# TOKENIZE + DATASETS
# ════════════════════════════════════════════════════════════════════════════
print("\nLoading tokenizer and pre-tokenizing...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("  Tokenizing train...")
tr_ids, tr_mask = tokenize_all([train_texts[i] for i in tr_idx], tokenizer, MAX_LEN)
print("  Tokenizing val...")
va_ids, va_mask = tokenize_all([train_texts[i] for i in va_idx], tokenizer, MAX_LEN)
print("  Tokenizing test...")
te_ids, te_mask = tokenize_all(test_texts, tokenizer, MAX_LEN)

pin = (DEVICE.type == "cuda")
tr_loader = DataLoader(
    TokenizedDataset(tr_ids, tr_mask, train_num_norm[tr_idx], y_log[tr_idx]),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=pin)
va_loader = DataLoader(
    TokenizedDataset(va_ids, va_mask, train_num_norm[va_idx], y_log[va_idx]),
    batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)
te_loader = DataLoader(
    TokenizedDataset(te_ids, te_mask, test_num_norm),
    batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)

# ════════════════════════════════════════════════════════════════════════════
# MODEL + OPTIMIZER
# ════════════════════════════════════════════════════════════════════════════
print(f"\nLoading {MODEL_NAME}...")
model = BERTRegressorV2(MODEL_NAME, N_NUM_FEATS, N_DROPOUT).to(DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

if RESUME_FROM and os.path.exists(RESUME_FROM):
    model.load_state_dict(torch.load(RESUME_FROM, map_location=DEVICE), strict=False)
    EPOCHS = EXTRA_EPOCHS
    LR     = RESUME_LR
    print(f"Resumed from {RESUME_FROM} — {EXTRA_EPOCHS} more epochs at LR={RESUME_LR}")
else:
    print("Training from scratch.")

param_groups  = get_llrd_params(model, LR, decay=LLRD_DECAY, weight_decay=WEIGHT_DECAY)
optimizer     = AdamW(param_groups)
total_steps   = (len(tr_loader) // GRAD_ACCUM) * EPOCHS
warmup_steps  = int(total_steps * WARMUP_FRAC)
scheduler     = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
criterion     = nn.MSELoss()

# DeBERTa-v3 keeps some weights in FP16 natively — GradScaler.unscale_() raises
# ValueError on FP16 gradients, so AMP must be disabled for DeBERTa.
use_amp = (DEVICE.type == "cuda") and ("deberta" not in MODEL_NAME.lower())
scaler  = torch.amp.GradScaler("cuda") if use_amp else None

print(f"Steps/epoch: {len(tr_loader)//GRAD_ACCUM:,}  |  Warmup: {warmup_steps}  |  LR: {LR}")
print(f"LLRD decay: {LLRD_DECAY}  |  Multi-sample dropout: {N_DROPOUT}  |  AMP: {use_amp}")

# ════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nTRAINING\n" + "="*60)

best_val_msle = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss = 0.0
    optimizer.zero_grad()
    t0 = time.time()

    for step, (input_ids, attention_mask, num_feats, labels) in enumerate(tr_loader, 1):
        input_ids      = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        num_feats      = num_feats.to(DEVICE)
        labels         = labels.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            preds = model(input_ids, attention_mask, num_feats)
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

    # ── Validation ──────────────────────────────────────────────────────────
    model.eval()
    va_preds = []
    with torch.no_grad():
        for input_ids, attention_mask, num_feats, _ in va_loader:
            out = model(
                input_ids.to(DEVICE), attention_mask.to(DEVICE), num_feats.to(DEVICE)
            ).cpu().numpy()
            va_preds.extend(out)

    va_preds       = np.array(va_preds, dtype=np.float32)
    va_damage_pred = np.clip(np.expm1(np.clip(va_preds, 0, None)), 0, None)
    val_msle       = mean_squared_log_error(damage_raw[va_idx], va_damage_pred)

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
    for input_ids, attention_mask, num_feats, _ in te_loader:
        out = model(
            input_ids.to(DEVICE), attention_mask.to(DEVICE), num_feats.to(DEVICE)
        ).cpu().numpy()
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

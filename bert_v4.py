"""
================================================================================
ATML NLP Project 2026 - BERT Regressor v4 (target: sub-6.0 MSLE)
================================================================================
Designed to beat bert_v2.py's 6.577 by combining 6 high-impact changes:

  1. DeBERTa-v2-base backbone
       Disentangled attention, more stable than v3 (AMP works), better than
       roberta-base on regression with numeric reasoning.

  2. Mean + Max pooling concatenated
       2x the BERT signal: mean captures average meaning, max captures
       salient "peak" tokens (e.g. the rare token "$500M" in a long doc).

  3. Event type embedding (32-dim)
       54 event types embedded directly and concatenated with the pooled
       representation. Replaces noisy text-only event detection.

  4. Three-head multi-task learning
       reg_head  → log1p(damage)              MSELoss
       clf_head  → P(damage > 0)              BCEWithLogitsLoss (zero/non-zero)
       q_head    → 50th/90th quantiles        Pinball (magnitude calibration)

       Combined loss: MSE + 0.3*BCE + 0.1*(Q50 + Q90)

       The quantile head forces the trunk representation to encode magnitude
       uncertainty, which calibrates the main reg_head against the heavy tail.

  5. Two-layer trunk (512 -> 256)
       More capacity to mix BERT pool with numeric features and event embedding.

  6. MAX_LEN 384, threshold search on val

Also retained from v2/v3:
  - LLRD (decay=0.9), cosine schedule (warmup 10%), multi-sample dropout (k=5)
  - Pre-tokenisation, gradient clipping, mixed precision when safe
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
SUBMISSION_PATH = "submission_bert_v4.csv"
MODEL_SAVE_PATH = "best_bert_v4.pt"

MODEL_NAME   = "microsoft/deberta-base"
# MODEL_NAME = "roberta-base"        # fallback (smallest, fastest)
# MODEL_NAME = "roberta-large"       # strongest; set BATCH_SIZE=8, GRAD_ACCUM=8
# Note: microsoft/deberta-v2-base does NOT exist on HF (v2 only ships xlarge+).
# microsoft/deberta-v3-base causes NaN with AMP; if you want v3, use deberta-v3-small.

MAX_LEN      = 384
BATCH_SIZE   = 8       # DeBERTa runs FP32 (no AMP) → halved from 16 to fit T4
GRAD_ACCUM   = 8       # effective batch stays 64
EPOCHS       = 3
LR           = 1e-5
LLRD_DECAY   = 0.9
WEIGHT_DECAY = 0.01
WARMUP_FRAC  = 0.10
VAL_SPLIT    = 0.10
RANDOM_STATE = 42
N_DROPOUT    = 5

# Multi-task loss weights
W_BCE        = 0.3
W_Q50        = 0.1
W_Q90        = 0.1

# Resume option
RESUME_FROM  = ""      # e.g. "best_bert_v2.pt" — strict=False works
EXTRA_EPOCHS = 2
RESUME_LR    = 2e-6

NUM_FEAT_COLS = [
    "log_mentioned_damage", "has_dollar_mention", "regex_flag_historical",
    "mentioned_deaths", "mentioned_injuries", "mentioned_homes",
    "mentioned_mph", "mentioned_inches", "mentioned_feet"
]
N_NUM_FEATS  = len(NUM_FEAT_COLS)
EVENT_EMB_DIM = 32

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
    def __init__(self, input_ids, attention_mask, num_feats, event_ids, labels=None):
        self.input_ids      = input_ids
        self.attention_mask = attention_mask
        self.num_feats      = num_feats
        self.event_ids      = event_ids
        self.labels         = labels if labels is not None else np.zeros(len(input_ids), dtype=np.float32)

    def __len__(self): return len(self.input_ids)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.input_ids[idx],      dtype=torch.long),
            torch.tensor(self.attention_mask[idx], dtype=torch.long),
            torch.tensor(self.num_feats[idx],      dtype=torch.float32),
            torch.tensor(self.event_ids[idx],      dtype=torch.long),
            torch.tensor(self.labels[idx],          dtype=torch.float32),
        )


# ─── MODEL ────────────────────────────────────────────────────────────────────
class BERTRegressorV4(nn.Module):
    """
    Encoder → mean+max pool → concat (numeric + event_emb)
         → multi-sample dropout → 2-layer trunk
         → 3 heads: regression, classification, quantile(50/90)
    """
    def __init__(self, model_name, n_num_feats, n_events, event_emb_dim=32, n_dropout=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden       = self.encoder.config.hidden_size

        self.event_emb = nn.Embedding(n_events + 1, event_emb_dim)  # +1 for <unk>
        self.dropouts  = nn.ModuleList([nn.Dropout(0.1) for _ in range(n_dropout)])

        # mean + max pool = 2 * hidden
        trunk_in = 2 * hidden + n_num_feats + event_emb_dim
        self.shared = nn.Sequential(
            nn.Linear(trunk_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.reg_head = nn.Linear(256, 1)
        self.clf_head = nn.Linear(256, 1)
        self.q_head   = nn.Linear(256, 2)   # (q50, q90)

    def _pool(self, last_hidden, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        mean = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        masked = last_hidden.masked_fill(mask == 0, -1e4)
        mx     = masked.max(1).values
        return torch.cat([mean, mx], dim=-1)   # (B, 2*hidden)

    def forward(self, input_ids, attention_mask, num_feats, event_ids):
        out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool(out.last_hidden_state, attention_mask)
        ev_emb = self.event_emb(event_ids)

        # Multi-sample dropout on BERT pool; numeric+event are not dropped
        trunks = []
        for d in self.dropouts:
            cat = torch.cat([d(pooled), num_feats, ev_emb], dim=-1)
            trunks.append(self.shared(cat))
        trunk = torch.stack(trunks).mean(0)

        reg_out = self.reg_head(trunk).squeeze(-1)   # log1p scale
        clf_out = self.clf_head(trunk).squeeze(-1)   # logit
        q_out   = self.q_head(trunk)                 # (B, 2) for q50, q90
        return reg_out, clf_out, q_out


def pinball_loss(pred, target, q):
    """Quantile / pinball loss for quantile q in (0, 1)."""
    diff = target - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


# ─── LAYER-WISE LR DECAY ──────────────────────────────────────────────────────
def get_llrd_params(model, base_lr, decay=0.9, weight_decay=0.01):
    no_decay = {"bias", "LayerNorm.weight", "layer_norm.weight"}

    encoder = model.encoder
    if hasattr(encoder.encoder, "layer"):
        layers = encoder.encoder.layer
    elif hasattr(encoder.encoder, "layers"):
        layers = encoder.encoder.layers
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

    # Encoder layers (LR rises toward top)
    for i, layer in enumerate(layers):
        layer_lr = base_lr * (decay ** (n_layers - 1 - i))
        for name, param in layer.named_parameters():
            if param.requires_grad:
                wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
                param_groups.append({"params": [param], "lr": layer_lr, "weight_decay": wd})

    # Heads + event embedding (full LR)
    for module in [model.shared, model.reg_head, model.clf_head, model.q_head, model.event_emb]:
        for name, param in module.named_parameters():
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

# Numeric features
train_num_raw = extract_num(train_rows, NUM_FEAT_COLS)
test_num_raw  = extract_num(test_rows,  NUM_FEAT_COLS)
num_mean = train_num_raw.mean(axis=0)
num_std  = train_num_raw.std(axis=0) + 1e-8
train_num_norm = np.nan_to_num((train_num_raw - num_mean) / num_std, nan=0.0).astype(np.float32)
test_num_norm  = np.nan_to_num((test_num_raw  - num_mean) / num_std, nan=0.0).astype(np.float32)

# Event type → integer ids (build from train, 0 = <unk> for unseen)
train_events = get_col(train_rows, "event_type", "<unk>")
test_events  = get_col(test_rows,  "event_type", "<unk>")
event_vocab  = {ev: i + 1 for i, ev in enumerate(sorted(set(train_events)))}
N_EVENTS     = len(event_vocab)
train_event_ids = np.array([event_vocab.get(e, 0) for e in train_events], dtype=np.int64)
test_event_ids  = np.array([event_vocab.get(e, 0) for e in test_events],  dtype=np.int64)
print(f"Event vocab size: {N_EVENTS} (+1 <unk>)")

# Targets
damage_raw = np.array([float(r["damage"] or 0) for r in train_rows])
y_log      = np.log1p(damage_raw).astype(np.float32)
y_binary   = (damage_raw > 0).astype(np.float32)

print(f"Train: {len(train_rows):,}  |  Test: {len(test_rows):,}")
print(f"Zero damage: {(damage_raw==0).mean():.1%}  |  Max: ${damage_raw.max():,.0f}")

tr_idx, va_idx = train_test_split(
    np.arange(len(train_rows)), test_size=VAL_SPLIT,
    random_state=RANDOM_STATE, stratify=(damage_raw > 0).astype(int)
)
print(f"Train split: {len(tr_idx):,}  |  Val split: {len(va_idx):,}")

# ════════════════════════════════════════════════════════════════════════════
# TOKENIZE
# ════════════════════════════════════════════════════════════════════════════
print(f"\nTokenizing at MAX_LEN={MAX_LEN}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("  Tokenizing train...")
tr_ids, tr_mask = tokenize_all([train_texts[i] for i in tr_idx], tokenizer, MAX_LEN)
print("  Tokenizing val...")
va_ids, va_mask = tokenize_all([train_texts[i] for i in va_idx], tokenizer, MAX_LEN)
print("  Tokenizing test...")
te_ids, te_mask = tokenize_all(test_texts, tokenizer, MAX_LEN)

pin = (DEVICE.type == "cuda")
tr_loader = DataLoader(
    TokenizedDataset(tr_ids, tr_mask, train_num_norm[tr_idx], train_event_ids[tr_idx], y_log[tr_idx]),
    batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=pin)
va_loader = DataLoader(
    TokenizedDataset(va_ids, va_mask, train_num_norm[va_idx], train_event_ids[va_idx], y_log[va_idx]),
    batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)
te_loader = DataLoader(
    TokenizedDataset(te_ids, te_mask, test_num_norm, test_event_ids),
    batch_size=BATCH_SIZE*2, shuffle=False, num_workers=2, pin_memory=pin)

# ════════════════════════════════════════════════════════════════════════════
# MODEL + OPTIMIZER
# ════════════════════════════════════════════════════════════════════════════
print(f"\nLoading {MODEL_NAME}...")
model = BERTRegressorV4(MODEL_NAME, N_NUM_FEATS, N_EVENTS, EVENT_EMB_DIM, N_DROPOUT).to(DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

if RESUME_FROM and os.path.exists(RESUME_FROM):
    missing, unexpected = model.load_state_dict(
        torch.load(RESUME_FROM, map_location=DEVICE), strict=False
    )
    print(f"Resumed from {RESUME_FROM} (missing={len(missing)} unexpected={len(unexpected)})")
    EPOCHS = EXTRA_EPOCHS
    LR     = RESUME_LR
else:
    print("Training from scratch.")

param_groups = get_llrd_params(model, LR, decay=LLRD_DECAY, weight_decay=WEIGHT_DECAY)
optimizer    = AdamW(param_groups)
total_steps  = (len(tr_loader) // GRAD_ACCUM) * EPOCHS
warmup_steps = int(total_steps * WARMUP_FRAC)
scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

criterion_mse = nn.MSELoss()
criterion_bce = nn.BCEWithLogitsLoss()

# DeBERTa (v1, v2, v3) fills masked attention with float32.min which overflows
# in FP16 → disable AMP for ANY deberta variant. RoBERTa is fine with AMP.
use_amp = (DEVICE.type == "cuda") and ("deberta" not in MODEL_NAME.lower())
scaler  = torch.amp.GradScaler("cuda") if use_amp else None

print(f"Steps/epoch: {len(tr_loader)//GRAD_ACCUM:,} | Warmup: {warmup_steps}")
print(f"Loss weights: MSE=1.0  BCE={W_BCE}  Q50={W_Q50}  Q90={W_Q90}")
print(f"MAX_LEN={MAX_LEN} | Effective batch={BATCH_SIZE*GRAD_ACCUM} | AMP={use_amp}")

# ════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nTRAINING\n" + "="*60)

best_val_msle  = float("inf")
best_threshold = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss = tr_mse = tr_bce = tr_q = 0.0
    optimizer.zero_grad()
    t0 = time.time()

    for step, (input_ids, attention_mask, num_feats, event_ids, labels) in enumerate(tr_loader, 1):
        input_ids      = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        num_feats      = num_feats.to(DEVICE)
        event_ids      = event_ids.to(DEVICE)
        labels         = labels.to(DEVICE)
        labels_binary  = (labels > 0).float()

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            reg_out, clf_out, q_out = model(input_ids, attention_mask, num_feats, event_ids)
            mse = criterion_mse(reg_out, labels)
            bce = criterion_bce(clf_out, labels_binary)
            q50 = pinball_loss(q_out[:, 0], labels, 0.5)
            q90 = pinball_loss(q_out[:, 1], labels, 0.9)
            loss = (mse + W_BCE * bce + W_Q50 * q50 + W_Q90 * q90) / GRAD_ACCUM

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        tr_loss += loss.item() * GRAD_ACCUM
        tr_mse  += mse.item()
        tr_bce  += bce.item()
        tr_q    += (q50.item() + q90.item())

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
                  f"loss={tr_loss/step:.4f}  mse={tr_mse/step:.4f}  "
                  f"bce={tr_bce/step:.4f}  q={tr_q/step:.4f}  {time.time()-t0:.0f}s")

    # ── Validation ──────────────────────────────────────────────────────────
    model.eval()
    va_reg, va_clf = [], []
    with torch.no_grad():
        for input_ids, attention_mask, num_feats, event_ids, _ in va_loader:
            r, c, _ = model(
                input_ids.to(DEVICE), attention_mask.to(DEVICE),
                num_feats.to(DEVICE), event_ids.to(DEVICE)
            )
            va_reg.extend(r.cpu().numpy())
            va_clf.extend(torch.sigmoid(c).cpu().numpy())

    va_reg = np.array(va_reg, dtype=np.float32)
    va_clf = np.array(va_clf, dtype=np.float32)
    va_dmg = np.clip(np.expm1(np.clip(va_reg, 0, None)), 0, None)
    va_true = damage_raw[va_idx]

    msle_no_thresh = mean_squared_log_error(va_true, va_dmg)
    best_t, best_m = 0.0, msle_no_thresh
    for t in np.arange(0.05, 0.95, 0.05):
        preds = np.clip(np.where(va_clf >= t, va_dmg, 0.0), 0, None)
        m = mean_squared_log_error(va_true, preds)
        if m < best_m:
            best_m, best_t = m, t

    print(f"\nEpoch {epoch}/{EPOCHS}  "
          f"train_loss={tr_loss/len(tr_loader):.4f}  "
          f"val_MSLE(no thresh)={msle_no_thresh:.5f}  "
          f"val_MSLE(t={best_t:.2f})={best_m:.5f}  "
          f"time={time.time()-t0:.0f}s")

    if best_m < best_val_msle:
        best_val_msle  = best_m
        best_threshold = best_t
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  --> Best saved  MSLE={best_val_msle:.5f}  threshold={best_threshold:.2f}")

print(f"\nBest val MSLE: {best_val_msle:.5f}  threshold={best_threshold:.2f}")

# ════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nINFERENCE\n" + "="*60)

model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
model.eval()

te_reg, te_clf = [], []
with torch.no_grad():
    for input_ids, attention_mask, num_feats, event_ids, _ in te_loader:
        r, c, _ = model(
            input_ids.to(DEVICE), attention_mask.to(DEVICE),
            num_feats.to(DEVICE), event_ids.to(DEVICE)
        )
        te_reg.extend(r.cpu().numpy())
        te_clf.extend(torch.sigmoid(c).cpu().numpy())

te_reg = np.array(te_reg, dtype=np.float32)
te_clf = np.array(te_clf, dtype=np.float32)
te_dmg = np.clip(np.expm1(np.clip(te_reg, 0, None)), 0, None)
final  = np.clip(np.where(te_clf >= best_threshold, te_dmg, 0.0), 0, None) \
         if best_threshold > 0 else te_dmg

with open(SUBMISSION_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "damage"])
    for id_, p in zip(ids_test, final):
        w.writerow([id_, p])

print(f"Rows      : {len(final):,}")
print(f"Zeros     : {(final < 1.0).sum():,}  ({100*(final < 1.0).mean():.1f}%)")
print(f"Mean      : ${final.mean():,.2f}")
print(f"Max       : ${final.max():,.0f}")
print(f"Threshold : {best_threshold:.2f}")
print(f"Saved     : {SUBMISSION_PATH}")

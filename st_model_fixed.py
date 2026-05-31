"""
================================================================================
ATML NLP Project 2026 - Sentence Transformer + TF-IDF (Fixed)
Target MSLE: ~5.5

Applies all fixes learned from TF-IDF tuning onto the ST model:
  1. Target encoding for event_type (not label encoding)
  2. Regressor trains on ALL rows, log1p target (not non-zero only)
  3. Regressor early stopping on NON-ZERO val rows only
  4. P(damage>0) appended as a feature to the regressor
  5. Faster LightGBM params (max_bin=127, num_leaves=63)
================================================================================
"""

import gc
import os
import re
import csv
import numpy as np
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error, roc_auc_score
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_PATH      = "/Users/apple/ATML_Project/clean_train.csv"
TEST_PATH       = "/Users/apple/ATML_Project/clean_test.csv"
SUBMISSION_PATH = "submission_st_fixed.csv"
EMB_CACHE_DIR   = "/Users/apple/ATML_Project/"

ST_MODEL      = "all-MiniLM-L6-v2"
ST_BATCH_SIZE = 256

VAL_SPLIT          = 0.15
RANDOM_STATE       = 42
OUTLIER_PERCENTILE = 99

NUM_FEAT_COLS = [
    "log_mentioned_damage", "has_dollar_mention", "regex_flag_historical",
    "mentioned_deaths", "mentioned_injuries", "mentioned_homes",
    "mentioned_mph", "mentioned_inches", "mentioned_feet"
]

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_col(rows, col, default=""):
    return [r.get(col, default) or default for r in rows]

def extract_num(rows, cols):
    return np.array(
        [[float(r.get(c, 0) or 0) for c in cols] for r in rows],
        dtype=np.float32
    )

_DIGIT_RE  = re.compile(r'\d')
_DOLLAR_KW = re.compile(r'\$|dollar|million|billion', re.IGNORECASE)

def text_hand_features(texts):
    feats = []
    for t in texts:
        if not isinstance(t, str):
            t = ""
        length  = len(t)
        words   = t.count(" ") + 1 if t else 0
        digits  = len(_DIGIT_RE.findall(t)) / max(length, 1)
        dollars = len(_DOLLAR_KW.findall(t))
        feats.append([length, words, digits, dollars])
    return csr_matrix(np.array(feats, dtype=np.float32))

# ════════════════════════════════════════════════════════════════════════════
# PHASE 1: LOAD DATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 1: LOAD DATA\n" + "="*55)

train_rows = load_csv(TRAIN_PATH)
test_rows  = load_csv(TEST_PATH)

train_bert   = get_col(train_rows, "combined_bert",  "no data")
test_bert    = get_col(test_rows,  "combined_bert",  "no data")
train_clean  = get_col(train_rows, "combined_clean", "no data")
test_clean   = get_col(test_rows,  "combined_clean", "no data")
train_events = get_col(train_rows, "event_type")
test_events  = get_col(test_rows,  "event_type")

train_num = extract_num(train_rows, NUM_FEAT_COLS)
test_num  = extract_num(test_rows,  NUM_FEAT_COLS)

damage_raw = np.array([float(r["damage"] or 0) for r in train_rows], dtype=np.float64)
ids_test   = get_col(test_rows, "id")

tr_idx, val_idx = train_test_split(
    np.arange(len(train_rows)), test_size=VAL_SPLIT, random_state=RANDOM_STATE
)
CAP           = np.percentile(damage_raw[tr_idx], OUTLIER_PERCENTILE)
damage_capped = np.clip(damage_raw, 0, CAP)
y_log         = np.log1p(damage_capped)
y_binary      = (damage_capped > 0).astype(np.float32)

print(f"Train: {len(tr_idx)} | Val: {len(val_idx)} | Cap: ${CAP:,.0f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2: TARGET ENCODING FOR event_type (train fold only — no leakage)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 2: TARGET ENCODING\n" + "="*55)

event_sum   = {}
event_nz    = {}
event_count = {}
for i in tr_idx:
    et = train_events[i]
    event_sum[et]   = event_sum.get(et, 0.0)  + y_log[i]
    event_nz[et]    = event_nz.get(et, 0.0)   + float(y_binary[i])
    event_count[et] = event_count.get(et, 0)  + 1

global_mean_log = y_log[tr_idx].mean()
global_nz_rate  = y_binary[tr_idx].mean()
te_mean = {et: event_sum[et] / event_count[et] for et in event_sum}
te_nz   = {et: event_nz[et]  / event_count[et] for et in event_nz}

def encode_event(events):
    mean_enc = np.array([te_mean.get(e, global_mean_log) for e in events], dtype=np.float32)
    nz_enc   = np.array([te_nz.get(e,   global_nz_rate)  for e in events], dtype=np.float32)
    return np.stack([mean_enc, nz_enc], axis=1)

train_event_feats = encode_event(train_events)
test_event_feats  = encode_event(test_events)
print(f"Unique event types: {len(te_mean)}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 3: SENTENCE TRANSFORMER EMBEDDINGS (cached)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 3: SENTENCE TRANSFORMER EMBEDDINGS\n" + "="*55)

cache_train = os.path.join(EMB_CACHE_DIR, "emb_train.npy")
cache_test  = os.path.join(EMB_CACHE_DIR, "emb_test.npy")

if os.path.exists(cache_train) and os.path.exists(cache_test):
    print("Loading cached embeddings...")
    train_emb = np.load(cache_train)
    test_emb  = np.load(cache_test)
else:
    from sentence_transformers import SentenceTransformer
    print(f"Encoding with {ST_MODEL} (~10-20 min CPU, ~2 min GPU)...")
    st = SentenceTransformer(ST_MODEL)
    train_emb = st.encode(train_bert, batch_size=ST_BATCH_SIZE, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True)
    test_emb  = st.encode(test_bert,  batch_size=ST_BATCH_SIZE, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True)
    np.save(cache_train, train_emb)
    np.save(cache_test,  test_emb)
    print(f"Embeddings cached to {EMB_CACHE_DIR}")
    del st; gc.collect()

print(f"Embedding shape: {train_emb.shape}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 4: TF-IDF + HAND FEATURES
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 4: TF-IDF + HAND FEATURES\n" + "="*55)

tfidf = TfidfVectorizer(
    max_features=10000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=3, strip_accents="unicode",
)
print("Fitting TF-IDF...")
tw_tr = tfidf.fit_transform(train_clean)
tw_te = tfidf.transform(test_clean)

print("Building hand features...")
hf_tr = text_hand_features(train_clean)
hf_te = text_hand_features(test_clean)

X_all = hstack([tw_tr, csr_matrix(train_emb),
                csr_matrix(train_num), csr_matrix(train_event_feats), hf_tr])
X_te  = hstack([tw_te, csr_matrix(test_emb),
                csr_matrix(test_num),  csr_matrix(test_event_feats),  hf_te])
X_tr  = X_all[tr_idx]
X_va  = X_all[val_idx]

print(f"Final feature matrix: {X_all.shape}")
del tw_tr, tw_te, train_emb, test_emb, hf_tr, hf_te
gc.collect()

# ════════════════════════════════════════════════════════════════════════════
# PHASE 5: STAGE 1 — BINARY CLASSIFIER
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 5: BINARY CLASSIFIER\n" + "="*55)

clf = lgb.LGBMClassifier(
    n_estimators=1000, learning_rate=0.1,
    num_leaves=63, max_depth=8,
    min_child_samples=50, max_bin=127,
    subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE, n_jobs=-1,
)
clf.fit(
    X_tr, y_binary[tr_idx],
    eval_set=[(X_va, y_binary[val_idx])],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
)

train_prob_all = clf.predict_proba(X_all)[:, 1]
val_prob       = train_prob_all[val_idx]
test_prob      = clf.predict_proba(X_te)[:, 1]
print(f"Classifier AUC: {roc_auc_score(y_binary[val_idx], val_prob):.4f} | best iter: {clf.best_iteration_}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 6: STAGE 2 — DAMAGE REGRESSOR
# Trains on all rows. Early stopping on non-zero val rows only.
# P(damage>0) appended as a feature.
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 6: DAMAGE REGRESSOR\n" + "="*55)

prob_tr = csr_matrix(train_prob_all[tr_idx].reshape(-1, 1))
prob_va = csr_matrix(train_prob_all[val_idx].reshape(-1, 1))
prob_te = csr_matrix(test_prob.reshape(-1, 1))

X_tr_aug = hstack([X_tr, prob_tr])
X_va_aug = hstack([X_va, prob_va])
X_te_aug = hstack([X_te, prob_te])

nz_va = y_binary[val_idx] == 1
print(f"Non-zero val rows for early stopping: {nz_va.sum()}")

reg = lgb.LGBMRegressor(
    n_estimators=2000, learning_rate=0.05,
    num_leaves=63, max_depth=8,
    min_child_samples=50, max_bin=127,
    subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    random_state=RANDOM_STATE, n_jobs=-1,
)
reg.fit(
    X_tr_aug, y_log[tr_idx],
    eval_set=[(X_va_aug[nz_va], y_log[val_idx][nz_va])],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
)
print(f"Regressor best iter: {reg.best_iteration_}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 7: EVALUATE & TUNE THRESHOLD
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 7: EVALUATE\n" + "="*55)

val_reg   = reg.predict(X_va_aug)
y_val_raw = np.expm1(np.clip(y_log[val_idx], 0, None))

reg_only = np.expm1(np.clip(val_reg, 0, None))
print(f"Regressor-only MSLE : {mean_squared_log_error(y_val_raw, reg_only):.5f}")

best_t, best_msle = 0.0, mean_squared_log_error(y_val_raw, reg_only)
for t in np.arange(0.05, 0.60, 0.05):
    preds = np.clip(np.where(val_prob >= t, reg_only, 0.0), 0, None)
    m = mean_squared_log_error(y_val_raw, preds)
    print(f"  threshold={t:.2f} -> MSLE={m:.5f}")
    if m < best_msle:
        best_msle, best_t = m, t

print(f"\nBest threshold: {best_t:.2f} -> Val MSLE = {best_msle:.5f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 8: SUBMISSION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 8: SUBMISSION\n" + "="*55)

test_reg    = np.expm1(np.clip(reg.predict(X_te_aug), 0, None))
final_preds = np.where(test_prob >= best_t, test_reg, 0.0) if best_t > 0 else test_reg
final_preds = np.clip(final_preds, 0, None)

with open(SUBMISSION_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "damage"])
    for id_, p in zip(ids_test, final_preds):
        w.writerow([id_, p])

print(f"Submission shape : {len(final_preds)}")
print(f"Damage stats     : min={final_preds.min():,.0f} | mean={final_preds.mean():,.0f} | max={final_preds.max():,.0f}")
print(f"Zero predictions : {(final_preds==0).sum()} / {len(final_preds)} ({100*(final_preds==0).mean():.1f}%)")
print(f"\nSaved to: {SUBMISSION_PATH}")

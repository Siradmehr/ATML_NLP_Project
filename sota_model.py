"""
================================================================================
ATML NLP Project 2026 - SOTA TF-IDF Model
Val MSLE: ~6.70  |  Submission: submission_sota.csv

Best-performing TF-IDF + LightGBM configuration. Key design decisions:

  1. TARGET ENCODING for event_type
       Each of the 54 event types is replaced with two numbers computed
       on the train fold only (no leakage):
         - mean log-damage for that event type
         - fraction of events with non-zero damage
       This gives a directly meaningful signal vs label encoding which
       implies a false ordering (Flood=3 > Hail=2).

  2. P(damage>0) AS A REGRESSOR FEATURE
       After training the binary classifier, its probability output is
       appended as an extra column when training the regressor. The
       regressor can then learn "predict near-zero when classifier is
       uncertain" without relying on a hard threshold.

  3. REGRESSOR TRAINS ON ALL ROWS (log1p target)
       Training only on non-zero rows causes the regressor to predict
       large values for everything (it has never seen a zero). Zero-damage
       rows that slip past the classifier then cause catastrophic errors.
       Training on all rows lets the model learn near-zero predictions for
       zero-damage features.

  4. EARLY STOPPING ON NON-ZERO VAL ROWS ONLY
       The 70% of zero-target rows pull val RMSE down fast, causing early
       stopping to fire before the model has fitted non-zero magnitudes.
       Evaluating only on non-zero val rows fixes this.
================================================================================
"""

import gc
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
TRAIN_PATH         = "/Users/apple/ATML_Project/clean_train.csv"
TEST_PATH          = "/Users/apple/ATML_Project/clean_test.csv"
SUBMISSION_PATH    = "submission_sota.csv"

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

train_clean  = get_col(train_rows, "combined_clean", "no weather data")
test_clean   = get_col(test_rows,  "combined_clean", "no weather data")
train_events = get_col(train_rows, "event_type")
test_events  = get_col(test_rows,  "event_type")

train_num  = extract_num(train_rows, NUM_FEAT_COLS)
test_num   = extract_num(test_rows,  NUM_FEAT_COLS)

damage_raw = np.array([float(r["damage"] or 0) for r in train_rows], dtype=np.float64)
ids_test   = [r["id"] for r in test_rows]

tr_idx, val_idx = train_test_split(
    np.arange(len(train_rows)), test_size=VAL_SPLIT, random_state=RANDOM_STATE
)
CAP           = np.percentile(damage_raw[tr_idx], OUTLIER_PERCENTILE)
damage_capped = np.clip(damage_raw, 0, CAP)
y_log         = np.log1p(damage_capped)
y_binary      = (damage_capped > 0).astype(np.float32)

print(f"Train: {len(tr_idx):,} | Val: {len(val_idx):,}")
print(f"Zero damage: {(y_binary[tr_idx]==0).sum():,} / {len(tr_idx):,} "
      f"({100*(y_binary[tr_idx]==0).mean():.1f}%)")
print(f"Cap value (99th pct): ${CAP:,.0f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2: TARGET ENCODING FOR event_type  ← KEY IMPROVEMENT 1
# Computed on train fold only — no leakage into val/test.
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 2: TARGET ENCODING\n" + "="*55)

event_sum, event_nz, event_count = {}, {}, {}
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

top5 = sorted(te_mean.items(), key=lambda x: -x[1])[:5]
bot5 = sorted(te_mean.items(), key=lambda x:  x[1])[:5]
print(f"Unique event types : {len(te_mean)}")
print(f"Highest avg damage : {[(k, f'{v:.2f}') for k, v in top5]}")
print(f"Lowest avg damage  : {[(k, f'{v:.2f}') for k, v in bot5]}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 3: TF-IDF + HAND FEATURES
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 3: TF-IDF + HAND FEATURES\n" + "="*55)

tfidf = TfidfVectorizer(
    max_features=15000, ngram_range=(1, 2),
    sublinear_tf=True, min_df=3, strip_accents="unicode",
)
print("Fitting TF-IDF (15k word + bigram features)...")
tw_tr = tfidf.fit_transform(train_clean)
tw_te = tfidf.transform(test_clean)

print("Building hand features (length, words, digit ratio, dollar keywords)...")
hf_tr = text_hand_features(train_clean)
hf_te = text_hand_features(test_clean)

X_all = hstack([tw_tr, csr_matrix(train_num),
                csr_matrix(train_event_feats), hf_tr])
X_te  = hstack([tw_te, csr_matrix(test_num),
                csr_matrix(test_event_feats),  hf_te])
X_tr  = X_all[tr_idx]
X_va  = X_all[val_idx]

print(f"Feature matrix: {X_all.shape}")
del tw_tr, tw_te, hf_tr, hf_te
gc.collect()

# ════════════════════════════════════════════════════════════════════════════
# PHASE 4: STAGE 1 — BINARY CLASSIFIER  (zero vs non-zero damage)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 4: BINARY CLASSIFIER\n" + "="*55)

clf = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.1,
    num_leaves=63,
    max_depth=8,
    min_child_samples=50,
    max_bin=127,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
clf.fit(
    X_tr, y_binary[tr_idx],
    eval_set=[(X_va, y_binary[val_idx])],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
)

# Predict on all train rows + val + test
train_prob_all = clf.predict_proba(X_all)[:, 1]
val_prob       = train_prob_all[val_idx]
test_prob      = clf.predict_proba(X_te)[:, 1]
print(f"Classifier AUC : {roc_auc_score(y_binary[val_idx], val_prob):.4f}")
print(f"Best iteration : {clf.best_iteration_}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 5: STAGE 2 — DAMAGE REGRESSOR  ← KEY IMPROVEMENTS 2, 3, 4
#
#  - P(damage>0) appended as a feature  [improvement 2]
#  - Trains on ALL rows, log1p target   [improvement 3]
#  - Early stopping on NON-ZERO val     [improvement 4]
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 5: DAMAGE REGRESSOR\n" + "="*55)

# Append P(damage>0) as the last feature column
prob_tr = csr_matrix(train_prob_all[tr_idx].reshape(-1, 1))
prob_va = csr_matrix(train_prob_all[val_idx].reshape(-1, 1))
prob_te = csr_matrix(test_prob.reshape(-1, 1))

X_tr_aug = hstack([X_tr, prob_tr])
X_va_aug = hstack([X_va, prob_va])
X_te_aug = hstack([X_te, prob_te])

# Use only non-zero val rows for early stopping
nz_va = y_binary[val_idx] == 1
print(f"Regressor trains on : {len(tr_idx):,} rows (all, including zeros)")
print(f"Early stopping on   : {nz_va.sum():,} non-zero val rows")

reg = lgb.LGBMRegressor(
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=8,
    min_child_samples=50,
    max_bin=127,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
reg.fit(
    X_tr_aug, y_log[tr_idx],
    eval_set=[(X_va_aug[nz_va], y_log[val_idx][nz_va])],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
)
print(f"Regressor best iter : {reg.best_iteration_}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 6: EVALUATE & TUNE THRESHOLD
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 6: EVALUATE\n" + "="*55)

val_reg   = reg.predict(X_va_aug)
y_val_raw = np.expm1(np.clip(y_log[val_idx], 0, None))
reg_only  = np.expm1(np.clip(val_reg, 0, None))

print(f"Regressor-only MSLE : {mean_squared_log_error(y_val_raw, reg_only):.5f}")

best_t, best_msle = 0.0, mean_squared_log_error(y_val_raw, reg_only)
for t in np.arange(0.05, 0.60, 0.05):
    preds = np.clip(np.where(val_prob >= t, reg_only, 0.0), 0, None)
    m = mean_squared_log_error(y_val_raw, preds)
    print(f"  threshold={t:.2f} -> MSLE={m:.5f}")
    if m < best_msle:
        best_msle, best_t = m, t

print(f"\nBest threshold : {best_t:.2f} -> Val MSLE = {best_msle:.5f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 7: SUBMISSION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*55 + "\nPHASE 7: SUBMISSION\n" + "="*55)

test_reg    = np.expm1(np.clip(reg.predict(X_te_aug), 0, None))
final_preds = np.where(test_prob >= best_t, test_reg, 0.0) if best_t > 0 else test_reg
final_preds = np.clip(final_preds, 0, None)

with open(SUBMISSION_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "damage"])
    for id_, p in zip(ids_test, final_preds):
        w.writerow([id_, p])

print(f"Submission shape : {len(final_preds):,}")
print(f"Damage stats     : min={final_preds.min():,.0f} | "
      f"mean={final_preds.mean():,.0f} | max={final_preds.max():,.0f}")
print(f"Zero predictions : {(final_preds==0).sum():,} / {len(final_preds):,} "
      f"({100*(final_preds==0).mean():.1f}%)")
print(f"\nSaved to: {SUBMISSION_PATH}")

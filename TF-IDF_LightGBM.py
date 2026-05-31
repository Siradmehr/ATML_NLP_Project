"""
================================================================================
ATML NLP Project 2026 - Severe Weather Damage Prediction
Standalone: LightGBM + TF-IDF Pipeline
================================================================================
"""

import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
TRAIN_CLEAN_PATH   = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_train.csv"
TEST_CLEAN_PATH    = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_test.csv"
SUBMISSION_PATH    = "submission_2.csv"

VAL_SPLIT          = 0.15
RANDOM_STATE       = 42
OUTLIER_PERCENTILE = 99

NUM_FEAT_COLS = [
    "log_mentioned_damage", "has_dollar_mention", "regex_flag_historical",
    "mentioned_deaths", "mentioned_injuries", "mentioned_homes",
    "mentioned_mph", "mentioned_inches", "mentioned_feet"
]

# ─── HELPER ───────────────────────────────────────────────────────────────────
def calculate_true_msle(y_true_log, y_pred_log):
    """Converts from log1p space back to raw dollars and computes true MSLE."""
    y_true_raw = np.expm1(np.clip(y_true_log, 0, None))
    y_pred_raw = np.expm1(np.clip(y_pred_log, 0, None))
    return mean_squared_log_error(y_true_raw, y_pred_raw)

# ════════════════════════════════════════════════════════════════════════════
# PHASE 1: LOAD DATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*50 + "\nPHASE 1: LOAD CLEANED DATA\n" + "="*50)

train = pd.read_csv(TRAIN_CLEAN_PATH)
test  = pd.read_csv(TEST_CLEAN_PATH)

# Fill NaNs
train["combined_clean"] = train["combined_clean"].fillna("no weather data")
test["combined_clean"]  = test["combined_clean"].fillna("no weather data")

train[NUM_FEAT_COLS] = train[NUM_FEAT_COLS].fillna(0)
test[NUM_FEAT_COLS]  = test[NUM_FEAT_COLS].fillna(0)

# ─── 85/15 Split ──────────────────────────────────────────────────────────────
tr_idx, val_idx = train_test_split(
    np.arange(len(train)), test_size=VAL_SPLIT, random_state=RANDOM_STATE
)

# ─── Target: cap computed ONLY on train fold to prevent leakage ───────────────
train["damage"] = train["damage"].astype(float)
CAP_VALUE = train["damage"].iloc[tr_idx].quantile(OUTLIER_PERCENTILE / 100)
train["damage_capped"] = train["damage"].clip(upper=CAP_VALUE)
y_all = np.log1p(train["damage_capped"].values)

print(f"Train fold : {len(tr_idx)} samples")
print(f"Val fold   : {len(val_idx)} samples")
print(f"Cap Value (99th pct of train fold): ${CAP_VALUE:,.0f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2: LIGHTGBM + TF-IDF
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*50 + "\nPHASE 2: LIGHTGBM + TF-IDF\n" + "="*50)

preprocessor = ColumnTransformer(transformers=[
    ("text", TfidfVectorizer(max_features=5000, ngram_range=(1, 2)), "combined_clean"),
    ("num",  "passthrough", NUM_FEAT_COLS)
])

X_tr = preprocessor.fit_transform(train.iloc[tr_idx])
X_va = preprocessor.transform(train.iloc[val_idx])
X_te = preprocessor.transform(test)

lgbm_model = lgb.LGBMRegressor(
    n_estimators=3000,
    learning_rate=0.05,
    random_state=RANDOM_STATE
)

lgbm_model.fit(
    X_tr, y_all[tr_idx],
    eval_set=[(X_va, y_all[val_idx])],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=50)
    ]
)

val_preds  = lgbm_model.predict(X_va)
test_preds = lgbm_model.predict(X_te)

val_msle = calculate_true_msle(y_all[val_idx], val_preds)
print(f"\nLGBM Val MSLE: {val_msle:.5f}")
print(f"Best iteration: {lgbm_model.best_iteration_}")

del X_tr, X_va, X_te, preprocessor
gc.collect()

# ════════════════════════════════════════════════════════════════════════════
# PHASE 3: GENERATE SUBMISSION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*50 + "\nPHASE 3: GENERATE SUBMISSION\n" + "="*50)

final_preds = np.expm1(test_preds)       # inverse log1p back to raw dollars
final_preds = np.clip(final_preds, 0, None)  # no negative damage values

submission = pd.DataFrame({"id": test["id"], "damage": final_preds})
submission.to_csv(SUBMISSION_PATH, index=False)

print(f"Submission shape : {submission.shape}")
print(f"Damage stats     : min={final_preds.min():,.0f} | "
      f"mean={final_preds.mean():,.0f} | max={final_preds.max():,.0f}")
print(f"\n✅ Saved to: {SUBMISSION_PATH}")
"""
================================================================================
ATML NLP Project 2026 - GloVe + TF-IDF + LightGBM
================================================================================
GloVe vectors (300-dim) averaged per document → PCA 300→64 → concatenated with
sparse TF-IDF → two-stage LightGBM (binary classifier + log1p regressor).

Required: glove.6B.300d.txt  (download from https://nlp.stanford.edu/data/glove.6B.zip)
Place in the same directory as this script or set GLOVE_PATH below.
================================================================================
"""
import gc, os, re, csv, time
import numpy as np
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_log_error, roc_auc_score
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_PATH   = "/Users/apple/ATML_Project/clean_train.csv"
TEST_PATH    = "/Users/apple/ATML_Project/clean_test.csv"
# TRAIN_PATH = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_train.csv"
# TEST_PATH  = "/kaggle/input/datasets/radmehrkarimian/atml-dataset-cleaned/clean_test.csv"
GLOVE_PATH   = "/Users/apple/ATML_Project/glove.6B.300d.txt"
EMB_DIR      = "/Users/apple/ATML_Project/"
SUB_PATH     = "submission_glove.csv"

GLOVE_DIM         = 300
PCA_DIMS          = 64
TFIDF_FEATS       = 10000
OUTLIER_PERCENTILE = 99.9
N_FOLDS           = 5
RANDOM_STATE      = 42
CHUNK             = 50000    # rows per embedding chunk (reduces peak RAM)

NUM_FEAT_COLS = [
    "log_mentioned_damage", "has_dollar_mention", "regex_flag_historical",
    "mentioned_deaths", "mentioned_injuries", "mentioned_homes",
    "mentioned_mph", "mentioned_inches", "mentioned_feet"
]

CLF_PARAMS = dict(
    n_estimators=2000, learning_rate=0.1, num_leaves=63, max_depth=8,
    min_child_samples=50, max_bin=127, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0, class_weight="balanced",
    random_state=RANDOM_STATE, n_jobs=-1,
)
REG_PARAMS = dict(
    n_estimators=3000, learning_rate=0.05, num_leaves=63, max_depth=8,
    min_child_samples=50, max_bin=127, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=1.0,
    random_state=RANDOM_STATE, n_jobs=-1,
)

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_col(rows, col, default=""):
    return [r.get(col, default) or default for r in rows]

def extract_num(rows, cols):
    return np.array([[float(r.get(c, 0) or 0) for c in cols] for r in rows], dtype=np.float32)

_DIGIT_RE  = re.compile(r"\d")
_DOLLAR_KW = re.compile(r"\$|dollar|million|billion", re.IGNORECASE)

def text_hand_features(texts):
    feats = []
    for t in texts:
        if not isinstance(t, str): t = ""
        length  = len(t)
        words   = t.count(" ") + 1 if t else 0
        digits  = len(_DIGIT_RE.findall(t)) / max(length, 1)
        dollars = len(_DOLLAR_KW.findall(t))
        feats.append([length, words, digits, dollars])
    return np.array(feats, dtype=np.float32)

def target_encode(events, indices, y_log, y_binary):
    ev_sum, ev_nz, ev_cnt = {}, {}, {}
    for i in indices:
        e = events[i]
        ev_sum[e] = ev_sum.get(e, 0.0) + float(y_log[i])
        ev_nz[e]  = ev_nz.get(e,  0.0) + float(y_binary[i])
        ev_cnt[e] = ev_cnt.get(e,  0)  + 1
    g_mean = float(y_log[indices].mean())
    g_nz   = float(y_binary[indices].mean())
    te_m   = {e: ev_sum[e]/ev_cnt[e] for e in ev_sum}
    te_n   = {e: ev_nz[e]/ev_cnt[e]  for e in ev_nz}
    return te_m, te_n, g_mean, g_nz

def apply_te(events, te_m, te_n, g_mean, g_nz):
    m = np.array([te_m.get(e, g_mean) for e in events], dtype=np.float32)
    n = np.array([te_n.get(e, g_nz)   for e in events], dtype=np.float32)
    return csr_matrix(np.stack([m, n], axis=1))

# ────────────────────────────────────────────────────────────────────────────
def load_glove(path, dim=300):
    """Load GloVe vectors into a dict. ~5 min for glove.6B.300d.txt."""
    print(f"Loading GloVe from {path} ...")
    t0 = time.time()
    vocab = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            vocab[parts[0]] = np.array(parts[1:], dtype=np.float32)
    print(f"  Loaded {len(vocab):,} vectors in {time.time()-t0:.0f}s")
    return vocab

def texts_to_glove(texts, glove, dim=300, chunk=CHUNK):
    """Average GloVe word vectors per document."""
    n = len(texts)
    out = np.zeros((n, dim), dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        for i, text in enumerate(texts[start:end], start):
            words = text.lower().split()
            vecs  = [glove[w] for w in words if w in glove]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        print(f"  GloVe emb {end:,}/{n:,}", end="\r")
    print()
    return out

# ════════════════════════════════════════════════════════════════════════════
# PHASE 1: LOAD DATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 1: LOAD DATA\n" + "="*60)

train_rows = load_csv(TRAIN_PATH)
test_rows  = load_csv(TEST_PATH)
N_TRAIN, N_TEST = len(train_rows), len(test_rows)

train_clean  = get_col(train_rows, "combined_clean", "no data")
test_clean   = get_col(test_rows,  "combined_clean", "no data")
train_bert   = get_col(train_rows, "combined_bert",  "no data")
test_bert    = get_col(test_rows,  "combined_bert",  "no data")
train_events = get_col(train_rows, "event_type")
test_events  = get_col(test_rows,  "event_type")
ids_test     = get_col(test_rows,  "id")

train_num = extract_num(train_rows, NUM_FEAT_COLS)
test_num  = extract_num(test_rows,  NUM_FEAT_COLS)
train_hf  = text_hand_features(train_clean)
test_hf   = text_hand_features(test_clean)

damage_raw = np.array([float(r["damage"] or 0) for r in train_rows], dtype=np.float64)
y_binary   = (damage_raw > 0).astype(np.float32)
CAP        = np.percentile(damage_raw, OUTLIER_PERCENTILE)
y_log      = np.log1p(np.clip(damage_raw, 0, CAP)).astype(np.float32)

print(f"Train: {N_TRAIN:,} | Test: {N_TEST:,}")
print(f"Non-zero: {y_binary.mean():.1%} | Cap ({OUTLIER_PERCENTILE}th pct): ${CAP:,.0f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2: GLOVE EMBEDDINGS (cached)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 2: GLOVE EMBEDDINGS\n" + "="*60)

EMB_TR = os.path.join(EMB_DIR, "emb_glove_train.npy")
EMB_TE = os.path.join(EMB_DIR, "emb_glove_test.npy")

if os.path.exists(EMB_TR) and os.path.exists(EMB_TE):
    print("Loading cached GloVe embeddings...")
    emb_tr = np.load(EMB_TR).astype(np.float32)
    emb_te = np.load(EMB_TE).astype(np.float32)
    print(f"  Train: {emb_tr.shape} | Test: {emb_te.shape}")
else:
    glove  = load_glove(GLOVE_PATH, dim=GLOVE_DIM)
    print("Computing train embeddings...")
    emb_tr = texts_to_glove(train_bert, glove, dim=GLOVE_DIM)
    print("Computing test embeddings...")
    emb_te = texts_to_glove(test_bert,  glove, dim=GLOVE_DIM)
    np.save(EMB_TR, emb_tr)
    np.save(EMB_TE, emb_te)
    print(f"Saved to {EMB_TR} / {EMB_TE}")
    del glove; gc.collect()

# ── PCA 300→64 ──────────────────────────────────────────────────────────────
print(f"PCA: {emb_tr.shape[1]} → {PCA_DIMS} dims...")
pca      = PCA(n_components=PCA_DIMS, svd_solver="randomized", random_state=RANDOM_STATE)
dense_tr = pca.fit_transform(emb_tr).astype(np.float32)
dense_te = pca.transform(emb_te).astype(np.float32)
print(f"Variance explained: {pca.explained_variance_ratio_.sum():.1%}")
del emb_tr, emb_te, pca; gc.collect()

# ════════════════════════════════════════════════════════════════════════════
# PHASE 3: TF-IDF (sparse)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 3: TF-IDF\n" + "="*60)

tfidf = TfidfVectorizer(
    max_features=TFIDF_FEATS, ngram_range=(1, 2),
    sublinear_tf=True, min_df=3, strip_accents="unicode",
)
tw_tr = tfidf.fit_transform(train_clean)
tw_te = tfidf.transform(test_clean)
print(f"TF-IDF: {tw_tr.shape}  nnz/row: {tw_tr.nnz/N_TRAIN:.0f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 4: 5-FOLD CV
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 4: 5-FOLD CV\n" + "="*60)

kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

oof_prob      = np.zeros(N_TRAIN, dtype=np.float32)
oof_log       = np.zeros(N_TRAIN, dtype=np.float32)
test_prob_acc = np.zeros(N_TEST,  dtype=np.float64)
test_log_acc  = np.zeros(N_TEST,  dtype=np.float64)

for fold, (tr_idx, val_idx) in enumerate(kf.split(np.arange(N_TRAIN), y_binary.astype(int))):
    print(f"\n── Fold {fold+1}/{N_FOLDS}  tr={len(tr_idx):,} val={len(val_idx):,} ──")

    te_m, te_n, g_mean, g_nz = target_encode(train_events, tr_idx, y_log, y_binary)
    te_feats_tr = apply_te([train_events[i] for i in tr_idx],  te_m, te_n, g_mean, g_nz)
    te_feats_va = apply_te([train_events[i] for i in val_idx], te_m, te_n, g_mean, g_nz)
    te_feats_te = apply_te(test_events,                        te_m, te_n, g_mean, g_nz)

    X_tr = hstack([tw_tr[tr_idx],  csr_matrix(dense_tr[tr_idx]),
                   csr_matrix(train_num[tr_idx]), csr_matrix(train_hf[tr_idx]),
                   te_feats_tr]).tocsr()
    X_va = hstack([tw_tr[val_idx], csr_matrix(dense_tr[val_idx]),
                   csr_matrix(train_num[val_idx]), csr_matrix(train_hf[val_idx]),
                   te_feats_va]).tocsr()
    X_te = hstack([tw_te, csr_matrix(dense_te),
                   csr_matrix(test_num), csr_matrix(test_hf),
                   te_feats_te]).tocsr()

    # Stage 1: Binary classifier
    clf = lgb.LGBMClassifier(**CLF_PARAMS)
    clf.fit(
        X_tr, y_binary[tr_idx],
        eval_set=[(X_va, y_binary[val_idx])],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    tr_prob = clf.predict_proba(X_tr)[:, 1]
    va_prob = clf.predict_proba(X_va)[:, 1]
    te_prob = clf.predict_proba(X_te)[:, 1]
    print(f"  CLF AUC={roc_auc_score(y_binary[val_idx], va_prob):.4f} iters={clf.best_iteration_}")
    oof_prob[val_idx] = va_prob
    test_prob_acc    += te_prob
    del clf; gc.collect()

    # Stage 2: Regressor (all rows, P(damage>0) appended, early stop on non-zero val)
    X_tr_aug = hstack([X_tr, csr_matrix(tr_prob.reshape(-1, 1))]).tocsr()
    X_va_aug = hstack([X_va, csr_matrix(va_prob.reshape(-1, 1))]).tocsr()
    X_te_aug = hstack([X_te, csr_matrix(te_prob.reshape(-1, 1))]).tocsr()
    nz_va    = (y_binary[val_idx] == 1)

    reg = lgb.LGBMRegressor(**REG_PARAMS)
    reg.fit(
        X_tr_aug, y_log[tr_idx],
        eval_set=[(X_va_aug[nz_va], y_log[val_idx][nz_va])],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    oof_log[val_idx] = reg.predict(X_va_aug)
    test_log_acc    += reg.predict(X_te_aug)
    print(f"  REG best_iter={reg.best_iteration_}")

    del reg, X_tr, X_va, X_te, X_tr_aug, X_va_aug, X_te_aug
    del tr_prob, va_prob, te_prob, te_feats_tr, te_feats_va, te_feats_te
    gc.collect()

test_prob_avg = (test_prob_acc / N_FOLDS).astype(np.float32)
test_log_avg  = (test_log_acc  / N_FOLDS).astype(np.float32)

# ════════════════════════════════════════════════════════════════════════════
# PHASE 5: THRESHOLD SEARCH (vs TRUE uncapped targets)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 5: THRESHOLD SEARCH\n" + "="*60)

oof_pred = np.expm1(np.clip(oof_log, 0, None))
msle_base = mean_squared_log_error(damage_raw, np.clip(oof_pred, 0, None))
print(f"OOF regressor-only MSLE: {msle_base:.5f}")

best_t, best_msle = 0.0, msle_base
for t in np.arange(0.05, 0.90, 0.05):
    preds = np.clip(np.where(oof_prob >= t, oof_pred, 0.0), 0, None)
    m = mean_squared_log_error(damage_raw, preds)
    print(f"  thresh={t:.2f} -> OOF MSLE={m:.5f}")
    if m < best_msle:
        best_msle, best_t = m, t

print(f"\nBest threshold: {best_t:.2f}  ->  OOF MSLE = {best_msle:.5f}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 6: SUBMISSION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60 + "\nPHASE 6: SUBMISSION\n" + "="*60)

test_pred   = np.expm1(np.clip(test_log_avg, 0, None))
final_preds = np.where(test_prob_avg >= best_t, test_pred, 0.0) if best_t > 0 else test_pred
final_preds = np.clip(final_preds, 0, None)

with open(SUB_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "damage"])
    for id_, p in zip(ids_test, final_preds):
        w.writerow([id_, p])

print(f"Rows    : {len(final_preds):,}")
print(f"Zeros   : {(final_preds==0).sum():,}  ({100*(final_preds==0).mean():.1f}%)")
print(f"Mean    : ${final_preds.mean():,.2f}")
print(f"Max     : ${final_preds.max():,.0f}")
print(f"OOF MSLE: {best_msle:.5f}")
print(f"Saved   : {SUB_PATH}")

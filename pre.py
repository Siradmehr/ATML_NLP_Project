"""
Weather Damage — Preprocessing Pipeline v2
===========================================
Changes from v1 (based on expert review):
  Fix 1. Keep TWO text versions:
           combined_clean      → lemmatized/stopwords removed (for TF-IDF/LGB)
           combined_bert       → boilerplate removed but grammar intact (for BERT)
  Fix 2. Empty string fallback → replace with "no weather data" placeholder
  Fix 3. Historical dollar mention detection → regex_flag_historical feature
  Fix 4. Outlier cap stored separately, NOT applied to dataset
         → applied inside CV loop to avoid data leakage
         → cap_value saved to disk for use in training scripts

Steps:
  1.  Load raw CSVs
  2.  Drop rows with null narratives
  3.  Extract structured numeric signals BEFORE any cleaning
        + historical dollar mention flag (Fix 3)
  4.  Expand NWS abbreviations
  5.  Remove NWS boilerplate
        → save result as combined_bert (Fix 1)
  6.  Lowercase + remove punctuation
  7.  Remove stopwords (keeping damage-signal words)
  8.  Lemmatize
  9.  Empty string fallback → "no weather data" (Fix 2)
        → save result as combined_clean
  10. Compute and save outlier cap value WITHOUT applying it (Fix 4)
  11. Save clean_train.csv, clean_test.csv, cap_value.json, report

Install:
  pip install pandas numpy nltk tqdm
  python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
"""

import re
import os
import json
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings("ignore")

# ─── Download NLTK data if needed ─────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        print(f"  Downloading NLTK '{pkg}'...")
        nltk.download(pkg, quiet=True)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TRAIN_PATH         = "/Users/apple/Downloads/train.csv"
TEST_PATH          = "/Users/apple/Downloads/test.csv"
OUT_TRAIN          = "clean_train.csv"
OUT_TEST           = "clean_test.csv"
OUT_CAP            = "cap_value.json"    # Fix 4: saved separately, not applied
REPORT_PATH        = "preprocessing_report.txt"
OUTLIER_PERCENTILE = 99
EMPTY_PLACEHOLDER  = "no weather data"  # Fix 2
# ──────────────────────────────────────────────────────────────────────────────

report_lines = []
def rlog(msg):
    print(msg)
    report_lines.append(msg)


# ════════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 1 — Load raw data")
rlog("="*60)

COLS  = ["id", "event_type", "episode_narrative", "event_narrative"]
train = pd.read_csv(TRAIN_PATH, usecols=COLS + ["damage"])
test  = pd.read_csv(TEST_PATH,  usecols=COLS)

rlog(f"  Raw train : {len(train):>7,} rows")
rlog(f"  Raw test  : {len(test):>7,} rows")
rlog(f"  Train null episode_narrative : {train['episode_narrative'].isna().sum():,} ({train['episode_narrative'].isna().mean():.1%})")
rlog(f"  Train null event_narrative   : {train['event_narrative'].isna().sum():,} ({train['event_narrative'].isna().mean():.1%})")
rlog(f"  Test  null episode_narrative : {test['episode_narrative'].isna().sum():,} ({test['episode_narrative'].isna().mean():.1%})")
rlog(f"  Test  null event_narrative   : {test['event_narrative'].isna().sum():,} ({test['event_narrative'].isna().mean():.1%})")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 2 — HANDLE NULL ROWS
# Both train and test: KEEP all rows, fill nulls with empty string.
#
# Rationale: test rows with null narratives still need predictions.
# For consistency, train null rows are kept too — the model learns
# what to predict when narratives are missing (typically damage=0,
# captured by the two-stage classifier on "no weather data" inputs).
# Dropping from train but keeping in test would mean the model has
# never seen null-narrative rows during training → blind at test time.
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 2 — Handle null narratives (fill, never drop)")
rlog("="*60)

# Train — fill nulls, keep all rows
tr_ep_nulls = train["episode_narrative"].isna().sum()
tr_ev_nulls = train["event_narrative"].isna().sum()
train["episode_narrative"] = train["episode_narrative"].fillna("")
train["event_narrative"]   = train["event_narrative"].fillna("")
rlog(f"  Train: kept ALL {len(train):,} rows")
rlog(f"         filled {tr_ep_nulls:,} null episode_narrative with empty string")
rlog(f"         filled {tr_ev_nulls:,} null event_narrative   with empty string")

# Test — same treatment
te_ep_nulls = test["episode_narrative"].isna().sum()
te_ev_nulls = test["event_narrative"].isna().sum()
test["episode_narrative"] = test["episode_narrative"].fillna("")
test["event_narrative"]   = test["event_narrative"].fillna("")
rlog(f"  Test : kept ALL {len(test):,} rows")
rlog(f"         filled {te_ep_nulls:,} null episode_narrative with empty string")
rlog(f"         filled {te_ev_nulls:,} null event_narrative   with empty string")
rlog(f"  Both: empty strings → '{EMPTY_PLACEHOLDER}' placeholder after cleaning")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 3 — EXTRACT NUMERIC SIGNALS + HISTORICAL FLAG  (Fix 3)
# Run on RAW text before any cleaning destroys formatting
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 3 — Extract numeric signals from raw text")
rlog("="*60)

_RE_DOLLAR_MIL    = re.compile(r'\$\s*([\d,]+\.?\d*)\s*million',   re.IGNORECASE)
_RE_DOLLAR_THOU   = re.compile(r'\$\s*([\d,]+\.?\d*)\s*thousand',  re.IGNORECASE)
_RE_DOLLAR_RAW    = re.compile(r'\$\s*([\d,]+\.?\d*)',              re.IGNORECASE)
_RE_DEATHS        = re.compile(r'(\d+)\s*(?:people?|persons?)?\s*(?:were\s+)?(?:killed|died|fatalities|deaths?)', re.IGNORECASE)
_RE_INJURIES      = re.compile(r'(\d+)\s*(?:people?|persons?)?\s*(?:were\s+)?injured', re.IGNORECASE)
_RE_HOMES         = re.compile(r'(\d+)\s*(?:homes?|houses?|residences?|structures?|buildings?)', re.IGNORECASE)
_RE_MPH           = re.compile(r'(\d+)\s*mph',                      re.IGNORECASE)
_RE_INCHES        = re.compile(r'(\d+\.?\d*)\s*inch(?:es)?',        re.IGNORECASE)
_RE_FEET          = re.compile(r'(\d+\.?\d*)\s*(?:ft|feet)',        re.IGNORECASE)

# Fix 3: words that suggest a dollar amount is historical/hypothetical
# If any of these appear within 60 chars before a dollar mention, flag it
_RE_HISTORICAL_CTX = re.compile(
    r'(?:since|previous|prior|last year|record|historic|back in|compared to|'
    r'in \d{4}|similar to|as much as|up to|nearly|almost|exceeded)\b'
    r'.{0,60}'
    r'(?:\$[\d,]+|\d+\s*million|\d+\s*thousand)',
    re.IGNORECASE
)

def extract_max_dollar(text):
    """
    Return largest dollar amount mentioned.
    Skips amounts that appear in historical context (Fix 3).
    """
    # Remove historical context matches first
    clean = _RE_HISTORICAL_CTX.sub(" ", str(text))
    total = 0.0
    for m in _RE_DOLLAR_MIL.findall(clean):
        try: total = max(total, float(m.replace(",","")) * 1_000_000)
        except: pass
    for m in _RE_DOLLAR_THOU.findall(clean):
        try: total = max(total, float(m.replace(",","")) * 1_000)
        except: pass
    for m in _RE_DOLLAR_RAW.findall(clean):
        try: total = max(total, float(m.replace(",","")))
        except: pass
    return total

def has_historical_dollar(text):
    """Flag 1 if text contains a dollar amount in historical/comparative context."""
    return int(bool(_RE_HISTORICAL_CTX.search(str(text))))

def extract_first_int(pattern, text, default=0):
    m = pattern.search(text)
    return int(m.group(1)) if m else default

def extract_first_float(pattern, text, default=0.0):
    m = pattern.search(text)
    return float(m.group(1)) if m else default

def extract_numeric_features(df):
    combined_raw = (df["episode_narrative"].fillna("") + " " +
                    df["event_narrative"].fillna(""))
    feats = pd.DataFrame(index=df.index)
    tqdm.pandas(desc="  dollar amounts")
    feats["mentioned_damage_usd"]     = combined_raw.progress_apply(extract_max_dollar)
    feats["regex_flag_historical"]    = combined_raw.apply(has_historical_dollar)  # Fix 3
    feats["mentioned_deaths"]         = combined_raw.apply(lambda t: extract_first_int(_RE_DEATHS,   t))
    feats["mentioned_injuries"]       = combined_raw.apply(lambda t: extract_first_int(_RE_INJURIES, t))
    feats["mentioned_homes"]          = combined_raw.apply(lambda t: extract_first_int(_RE_HOMES,    t))
    feats["mentioned_mph"]            = combined_raw.apply(lambda t: extract_first_int(_RE_MPH,      t))
    feats["mentioned_inches"]         = combined_raw.apply(lambda t: extract_first_float(_RE_INCHES, t))
    feats["mentioned_feet"]           = combined_raw.apply(lambda t: extract_first_float(_RE_FEET,   t))
    feats["log_mentioned_damage"]     = np.log1p(feats["mentioned_damage_usd"])
    feats["has_dollar_mention"]       = (feats["mentioned_damage_usd"] > 0).astype(int)
    return feats

rlog("  Extracting from train...")
train_numeric = extract_numeric_features(train)
rlog("  Extracting from test...")
test_numeric  = extract_numeric_features(test)

hist_train = train_numeric["regex_flag_historical"].sum()
rlog(f"  Train rows with dollar mention     : {train_numeric['has_dollar_mention'].sum():,} ({train_numeric['has_dollar_mention'].mean():.1%})")
rlog(f"  Train rows with HISTORICAL context : {hist_train:,} ({hist_train/len(train):.1%})  ← Fix 3")
rlog(f"  Train max mentioned damage         : ${train_numeric['mentioned_damage_usd'].max():,.0f}")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 4 — EXPAND ABBREVIATIONS
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 4 — Expand abbreviations")
rlog("="*60)

ABBREV_MAP = {
    r'\bmph\b'             : 'miles per hour',
    r'\bkph\b'             : 'kilometers per hour',
    r'\bkts?\b'            : 'knots',
    r'\bft\b'              : 'feet',
    r'\bin\b'              : 'inches',
    r'\bmi\b'              : 'miles',
    r'\bkm\b'              : 'kilometers',
    r'\bcm\b'              : 'centimeters',
    r'\bmm\b'              : 'millimeters',
    r'\bnws\b'             : 'national weather service',
    r'\bsvr\b'             : 'severe',
    r'\btor\b'             : 'tornado',
    r'\bwfo\b'             : 'weather forecast office',
    r'\bspc\b'             : 'storm prediction center',
    r'\bef(\d)\b'          : r'ef\1 tornado',
    r'\bcat\.?\s*(\d)\b'   : r'category \1',
    r'\bam\b'              : 'morning',
    r'\bpm\b'              : 'afternoon',
    r'\b(?:edt|cst|mst|pst|est|cdt|mdt|pdt|utc)\b' : '',
    r'\bapprox\.?\b'       : 'approximately',
    r'\bdept\.?\b'         : 'department',
    r'\bemerg\.?\b'        : 'emergency',
    r'\bmgmt\.?\b'         : 'management',
}

def expand_abbreviations(text):
    text = str(text).lower()
    for pattern, replacement in ABBREV_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text

rlog(f"  {len(ABBREV_MAP)} abbreviation patterns defined")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 5 — REMOVE NWS BOILERPLATE
#           → output saved as combined_bert  (Fix 1)
#             Grammar/punctuation intact for BERT self-attention
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 5 — Remove NWS boilerplate → save as combined_bert (Fix 1)")
rlog("="*60)

NWS_BOILERPLATE = [
    r'the national weather service(?: in \w+)?(?: has)?(?: issued)?',
    r'issued by the national weather service',
    r'at \d{1,2}:\d{2} (?:am|pm)(?: \w{3})?',
    r'on \w+(?:day)?,?\s+\w+ \d{1,2},?\s+\d{4}',
    r'this is a (?:particularly )?dangerous situation',
    r'take shelter immediately',
    r'this storm was located',
    r'moving (?:toward|towards|northeast|northwest|southeast|southwest|north|south|east|west)',
    r'trained weather spotters? reported',
    r'law enforcement reported',
    r'the following (?:counties|areas|locations)',
    r'a (?:severe )?thunderstorm warning',
    r'a tornado warning',
    r'a flash flood warning',
    r'doppler radar indicated',
    r'radar indicated',
]
_NWS_RE = re.compile("|".join(NWS_BOILERPLATE), flags=re.IGNORECASE)
_WS_RE  = re.compile(r"\s{2,}")

def remove_boilerplate(text):
    text = _NWS_RE.sub(" ", str(text))
    return _WS_RE.sub(" ", text).strip()

def make_bert_text(ep, ev):
    """
    Fix 1: BERT version — abbreviations expanded + boilerplate removed,
    but punctuation, casing, and stopwords are kept intact
    for BERT's self-attention to use.
    """
    ep_clean = remove_boilerplate(expand_abbreviations(ep))
    ev_clean = remove_boilerplate(expand_abbreviations(ev))
    combined = (ep_clean + " " + ev_clean).strip()
    # Fix 2: empty fallback
    return combined if combined.strip() else EMPTY_PLACEHOLDER

rlog("  Building combined_bert for train...")
tqdm.pandas(desc="  bert text [train]")
train["combined_bert"] = [
    make_bert_text(ep, ev)
    for ep, ev in tqdm(
        zip(train["episode_narrative"], train["event_narrative"]),
        total=len(train), desc="  bert text [train]"
    )
]

rlog("  Building combined_bert for test...")
test["combined_bert"] = [
    make_bert_text(ep, ev)
    for ep, ev in tqdm(
        zip(test["episode_narrative"], test["event_narrative"]),
        total=len(test), desc="  bert text [test]"
    )
]

bert_empty_tr = (train["combined_bert"] == EMPTY_PLACEHOLDER).sum()
bert_empty_te = (test["combined_bert"]  == EMPTY_PLACEHOLDER).sum()
rlog(f"  combined_bert empty fallbacks — train: {bert_empty_tr}  test: {bert_empty_te}")


# ════════════════════════════════════════════════════════════════════════════════
# STEPS 6-9 — FULL CLEAN PIPELINE → combined_clean  (for TF-IDF / LGB)
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEPS 6-9 — Deep cleaning → combined_clean (for TF-IDF/LGB)")
rlog("="*60)

STOP_WORDS = set(stopwords.words("english"))
KEEP_WORDS = {
    "no", "not", "few", "several", "many", "large", "small",
    "major", "minor", "severe", "significant", "widespread",
    "heavy", "strong", "weak", "multiple", "numerous",
}
STOP_WORDS -= KEEP_WORDS

lemmatizer = WordNetLemmatizer()
_RE_PUNCT  = re.compile(r"[^a-z\s]")
_RE_WS2    = re.compile(r"\s+")

def full_clean(ep, ev):
    """
    Full deep clean pipeline:
    expand abbrevs → remove boilerplate → lowercase
    → strip punctuation → remove stopwords → lemmatize
    → empty fallback (Fix 2)
    """
    # Start from bert text (abbrevs + boilerplate already handled)
    text = remove_boilerplate(
        expand_abbreviations(str(ep) + " " + str(ev))
    ).lower()

    # Remove punctuation and digits
    text   = _RE_PUNCT.sub(" ", text)
    tokens = _RE_WS2.sub(" ", text).strip().split()

    # Remove stopwords
    tokens = [t for t in tokens if t not in STOP_WORDS]

    # Lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    # Remove very short tokens
    tokens = [t for t in tokens if len(t) > 2]

    result = " ".join(tokens).strip()

    # Fix 2: empty string fallback
    return result if result else EMPTY_PLACEHOLDER

rlog("  Building combined_clean for train...")
train["combined_clean"] = [
    full_clean(ep, ev)
    for ep, ev in tqdm(
        zip(train["episode_narrative"], train["event_narrative"]),
        total=len(train), desc="  clean [train]"
    )
]

rlog("  Building combined_clean for test...")
test["combined_clean"] = [
    full_clean(ep, ev)
    for ep, ev in tqdm(
        zip(test["episode_narrative"], test["event_narrative"]),
        total=len(test), desc="  clean [test]"
    )
]

# Quality checks
clean_empty_tr = (train["combined_clean"] == EMPTY_PLACEHOLDER).sum()
clean_empty_te = (test["combined_clean"]  == EMPTY_PLACEHOLDER).sum()

orig_len  = (train["episode_narrative"].str.len() +
             train["event_narrative"].str.len()).mean()
clean_len = train["combined_clean"].str.len().mean()
bert_len  = train["combined_bert"].str.len().mean()

rlog(f"  Avg chars — original: {orig_len:.0f}  combined_clean: {clean_len:.0f}  combined_bert: {bert_len:.0f}")
rlog(f"  Reduction  — combined_clean: {(1-clean_len/orig_len):.1%}  combined_bert: {(1-bert_len/orig_len):.1%}")
rlog(f"  Empty fallbacks — combined_clean train: {clean_empty_tr}  test: {clean_empty_te}  ← Fix 2")
rlog(f"  Empty fallbacks — combined_bert  train: {bert_empty_tr}  test: {bert_empty_te}")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 10 — OUTLIER ANALYSIS  (Fix 4: compute cap but DO NOT apply it)
# The cap is saved to cap_value.json and applied inside the CV loop
# to avoid data leakage from validation folds
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 10 — Outlier analysis (cap saved, NOT applied — Fix 4)")
rlog("="*60)

rlog("  Damage distribution:")
rlog(f"    zeros  : {(train['damage']==0).sum():,} ({(train['damage']==0).mean():.1%})")
rlog(f"    nonzero: {(train['damage']>0).sum():,} ({(train['damage']>0).mean():.1%})")
for p in [50, 75, 90, 95, 99, 99.9]:
    rlog(f"    p{p:<5}: ${train['damage'].quantile(p/100):>15,.0f}")
rlog(f"    max    : ${train['damage'].max():>15,.0f}")

cap_value = float(train["damage"].quantile(OUTLIER_PERCENTILE / 100))
rlog(f"\n  Cap value (p{OUTLIER_PERCENTILE}): ${cap_value:,.0f}")
rlog(f"  Rows above cap: {(train['damage'] > cap_value).sum():,} ({(train['damage'] > cap_value).mean():.2%})")

# Save cap value to JSON — training scripts import this
cap_data = {
    "outlier_percentile" : OUTLIER_PERCENTILE,
    "cap_value"          : cap_value,
    "note"               : (
        "Apply this cap INSIDE your CV training fold only. "
        "Do NOT apply it to the full dataset here to avoid data leakage. "
        "Usage: y_tr_capped = np.clip(y_tr, 0, cap_value)"
    )
}
with open(OUT_CAP, "w") as f:
    json.dump(cap_data, f, indent=2)
rlog(f"\n  ✅ Cap value saved to {OUT_CAP}  ← Fix 4")
rlog(f"  damage_log = log1p(damage) still computed on ORIGINAL uncapped values")

# Add log target on original uncapped damage
train["damage_log"] = np.log1p(train["damage"])

rlog(f"\n  Usage in training scripts:")
rlog(f"    import json")
rlog(f"    cap = json.load(open('cap_value.json'))['cap_value']")
rlog(f"    y_tr_capped = np.clip(y_tr_raw, 0, cap)  # inside CV fold only")


# ════════════════════════════════════════════════════════════════════════════════
# STEP 11 — ASSEMBLE & SAVE
# ════════════════════════════════════════════════════════════════════════════════
rlog("\n" + "="*60)
rlog("STEP 11 — Assemble and save")
rlog("="*60)

train = pd.concat([train.reset_index(drop=True),
                   train_numeric.reset_index(drop=True)], axis=1)
test  = pd.concat([test.reset_index(drop=True),
                   test_numeric.reset_index(drop=True)],  axis=1)

# Drop raw columns — clean versions replace them
train.drop(columns=["episode_narrative", "event_narrative"], inplace=True)
test.drop(columns=["episode_narrative",  "event_narrative"], inplace=True)

rlog(f"\n  Final train columns ({len(train.columns)}):")
for c in train.columns:
    rlog(f"    {c:<40} dtype:{str(train[c].dtype):<10}  nulls:{train[c].isna().sum()}")

rlog(f"\n  Final test columns ({len(test.columns)}):")
for c in test.columns:
    rlog(f"    {c:<40} dtype:{str(test[c].dtype):<10}  nulls:{test[c].isna().sum()}")

train.to_csv(OUT_TRAIN, index=False)
test.to_csv(OUT_TEST,   index=False)

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report_lines))

rlog(f"\n  ✅ clean_train.csv       ({len(train):,} rows × {len(train.columns)} cols)")
rlog(f"  ✅ clean_test.csv        ({len(test):,} rows × {len(test.columns)} cols)")
rlog(f"  ✅ cap_value.json        (p{OUTLIER_PERCENTILE} cap = ${cap_value:,.0f})")
rlog(f"  ✅ preprocessing_report.txt")

rlog("""
╔══════════════════════════════════════════════════════════════╗
║  PREPROCESSING COMPLETE — Column Guide                       ║
╠══════════════════════════════════════════════════════════════╣
║  TEXT COLUMNS                                                ║
║  combined_bert       → for BERT/Transformers                 ║
║    (grammar intact, only boilerplate removed)                ║
║  combined_clean      → for TF-IDF / LightGBM                ║
║    (lemmatized, stopwords removed, deep cleaned)             ║
╠══════════════════════════════════════════════════════════════╣
║  TARGET COLUMNS (train only)                                 ║
║  damage              → original raw damage value             ║
║  damage_log          → log1p(damage) — model target          ║
║  NOTE: apply cap_value.json inside CV fold only (Fix 4)      ║
╠══════════════════════════════════════════════════════════════╣
║  NUMERIC FEATURES                                            ║
║  mentioned_damage_usd    → largest $ amount in text          ║
║  log_mentioned_damage    → log1p of above                    ║
║  has_dollar_mention      → 1 if any $ found                  ║
║  regex_flag_historical   → 1 if $ appears in historical ctx  ║
║  mentioned_deaths        → death count from text             ║
║  mentioned_injuries      → injury count from text            ║
║  mentioned_homes         → home/building count from text     ║
║  mentioned_mph           → wind speed from text              ║
║  mentioned_inches        → precipitation from text           ║
║  mentioned_feet          → flood depth from text             ║
╚══════════════════════════════════════════════════════════════╝
""")
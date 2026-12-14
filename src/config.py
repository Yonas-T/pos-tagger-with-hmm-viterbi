"""Project-wide settings. Every script imports from here so one change applies everywhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_WIC = ROOT / "data" / "raw" / "wic.vert.gz"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
PHASE1_OUT = OUTPUTS_DIR / "phase1_preprocessing"

SEED = 42                      # used for the article-level split (and later phases)
SPLIT = (0.8, 0.1, 0.1)        # train / validation / test share of ARTICLES

# Preprocessing switches (logged in the report; can be compared on validation later)
NORMALIZE_HOMOPHONES = True    # merge interchangeable Ethiopic letters (ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ, ፀ→ጸ, ...)
MWE_MODE = "split"             # WIC multi-word tokens: "split" (each part keeps the tag) or "join" (w1_w2)

PUNC_TAG = "PUNC"

# ---- Phase 2: HMM estimation
MODELS_DIR = ROOT / "models"
PHASE2_OUT = OUTPUTS_DIR / "phase2_hmm"
TUNE_ALPHAS = [1.0, 0.1, 0.01, 0.001]   # add-alpha smoothing, shared by pi, A and B
TUNE_KS = [1, 2]                       # training words with frequency <= k become <UNK>
TUNE_UNK_MODES = ["single", "classes"]  # one <UNK>, or surface-feature classes (optional extension)

# ---- Phase 6: GPAC
RAW_DIR = ROOT / "data" / "raw"
GPAC_CANDIDATES = ["GPAC.txt", "GPAC.txt.gz", "GPAC.zip", "gpac.txt"]  # first one found in data/raw is used
PHASE6_OUT = OUTPUTS_DIR / "phase6_gpac"
GPAC_WINDOWS = 8000         # random byte positions spread over the whole file (GPAC.txt has no line breaks)
GPAC_WINDOW_BYTES = 4096    # bytes read at each position (~1,300 Ethiopic characters)
GPAC_N_SAMPLE = 600         # sentences tagged automatically (spec: at least 500)
GPAC_N_MANUAL = 25          # sentences for manual tagging (spec: at least 20)
GPAC_MIN_TOKENS, GPAC_MAX_TOKENS = 4, 40

# Owner: Shared
"""Shared constants, file paths, and default hyperparameters for Team 39 (Project 8)."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "ml-1m"
RATINGS_FILE = RAW_DATA_DIR / "ratings.dat"
MOVIES_FILE = RAW_DATA_DIR / "movies.dat"
PROCESSED_DATA_PATH = DATA_DIR / "ml1m_processed.pkl"
ITEM2TITLE_PATH = DATA_DIR / "item2title.json"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
SASREC_CHECKPOINT_PATH = CHECKPOINTS_DIR / "sasrec_best.pt"
GRU4REC_CHECKPOINT_PATH = CHECKPOINTS_DIR / "gru4rec_best.pt"

RESULTS_DIR = PROJECT_ROOT / "results"
BASELINES_CSV = RESULTS_DIR / "baselines.csv"
FINAL_RESULTS_CSV = RESULTS_DIR / "final_results.csv"
ERROR_ANALYSIS_BUCKETS_CSV = RESULTS_DIR / "error_analysis_buckets.csv"
FAILURE_CASES_JSON = RESULTS_DIR / "failure_cases.json"

REPORT_DIR = PROJECT_ROOT / "report"

# Sequence & dataset constants
PAD_ID = 0
MAX_LEN = 100
MIN_USER_INTERACTIONS = 5
SEED = 42
TOP_K = 10

# Shared model & training defaults (RTX 4060 8 GB VRAM)
EMBED_DIM = 64
NUM_BLOCKS = 2
NUM_HEADS = 2
DROPOUT = 0.2

GRU_HIDDEN_DIM = 64
GRU_NUM_LAYERS = 1

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 30

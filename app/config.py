"""
Global configuration module.
Loads environment variables and YAML state into module-level globals.
Complies with: ALWAYS USE GLOBAL VARIABLES, NEVER HARDCODE VALUES IN CODE.
"""
from __future__ import annotations
import os
import uuid
import yaml
from pathlib import Path
from dotenv import load_dotenv

# Load .env first
load_dotenv()

# Globals (populated at import)
STATE_DIR: str
CONFIG_YAML: Path
RAW_CFG: dict

# Global control
ITERATIONS: int

# arXiv globals
ARXIV_QUERY: str
ARXIV_CATEGORY: str
ARXIV_MAX_RESULTS: int
ARXIV_MAX_DAYS: int
ARXIV_PARSE_PDFS: bool
ARXIV_CACHE_PER_RUN: bool
KB_MAX_TOKENS_PER_PAPER: int

# Concept extraction globals
SUMMARIZER_TYPE: str
CONCEPTS_MAX_KEYWORDS: int
CONCEPTS_SUMMARY_SENTENCES: int
SUMMARIZER_LANG: str
GENE_PATTERNS: list

# Model globals
VOCAB_SIZE: int
D_MODEL: int
N_HEADS: int
N_LAYERS_TOKEN: int
N_LAYERS_SEGMENT: int
SEGMENT_LENGTH: int
PAD_ID: int
DROPOUT: float
DEVICE: str
POSENC_MAX_LEN: int
FF_MULTIPLIER: int
ACTIVATION: str
POSENC_BASE: float
SYNTH_TOKEN_MIN: int
FREQ_MIN_WORD_LEN: int
NORM_TYPE: str
ENABLE_MOE: bool
MOE_EXPERTS: int
MOE_TOPK: int

# ACT globals
MAX_ACT_STEPS: int
HALTING_THRESHOLD: float

# Training globals
TRAIN_BATCH_SIZE: int
TRAIN_SEQ_LEN: int
TRAIN_MAX_STEPS: int
TRAIN_LR: float
VAL_EVERY_N: int
EARLY_STOP_PATIENCE: int
EARLY_STOP_MIN_DELTA: float
TRAIN_MAX_WALLTIME_SEC: int
TRAIN_USE_AGENT: bool

# Evolution globals
EVOLVE_ALWAYS_ACCEPT: bool
EVOLVE_MAX_CHANGES: int
EVOLVE_RULES: dict

# LLM globals
LLM_ENABLE: bool
LLM_API_URL: str
LLM_MODEL: str
LLM_TEMPERATURE: float
LLM_MAX_TOKENS: int
LLM_TIMEOUT: int
LLM_KEYWORDS_LIMIT: int
LLM_MODE: str
LLM_SYSTEM_PROMPT: str

# Runtime globals
RUN_ID: str
RUN_DIR: Path
PROPOSALS_DIR: Path
APPLIED_DIR: Path
CURRENT_ITER_DIR: str
ITER_DIR_PREFIX: str
ITER_DIR_PAD: int

# Artifact filenames
ARXIV_PAPERS_FILE: str
CONCEPTS_FILE: str
TRAIN_SUMMARY_FILE: str
OBJECTIVE_FILE: str
PROPOSAL_JSON_NAME: str
LLM_RAW_FILE: str
LLM_PARSED_FILE: str
LLM_ERROR_FILE: str
TRAIN_METRICS_FILE: str

# Memory/KB globals
MEMORY_ENABLE: bool
MEMORY_FILE: Path
MEMORY_TOPK_RECALL: int

# Decision gating globals
GATE_ENABLE: bool
GATE_MIN_HITS: int
GATE_REQUIRE_IMPROVEMENT: bool

# Multi-objective objective globals
WEIGHTS_MODE: str  # fixed|bandit|pareto
W_B: float
W_S: float
W_F: float
W_A: float
BANDIT_EPSILON: float
F_NORM_DIV: float
OBJ_EPS: float
BANDIT_ARMS: list
BANDIT_ALPHA: float
PARETO_MIN_WEIGHT: float
RL_GAMMA: float
ARC_ACC_SCALE: float
ARC_ENABLE: bool
ARC_DATA_DIR: str
ARC_MODE: str
ARC_MAX_TASKS: int
ARC_SHUFFLE: bool
ARC_TRAIN_SUBDIR: str
ARC_EVAL_SUBDIR: str
ARC_COLOR_VOCAB: int
ARC_FLATTEN_ORDER: str
ARC_TOKEN_BASE_ID: int
ARC_BOS_ID: int
ARC_SEP_ID: int
ARC_EOS_ID: int
ARC_OUTPUT_HEADER: bool
ARC_DIM_MAX: int
ARC_DIM_TOKEN_BASE_ID: int
ARC_TRIALS: int
ARC_DECODE_MAX_TOKENS: int
ARC_EVAL_AFTER_TRAIN: bool
ARC_SAMPLING_TAU: float
ARC_LOG_PER_TASK: bool
ARC_TRAIN_INDEX_FILE: str
ARC_EVAL_INDEX_FILE: str
ARC_TRAIN_FILE: str
ARC_TRAIN_SOL_FILE: str
ARC_EVAL_FILE: str
ARC_EVAL_SOL_FILE: str
ARC_TEST_FILE: str
ARC_SUBMISSION_FILE: str
ARC_USE_TEST_AS_TRAIN: bool
ARC_SUBMIT_AFTER_TRAIN: bool
ARC_SUBMISSION_OUT: str

# ARC steering globals
ARC_STEER_ENABLE: bool
ARC_STEER_ACCURACY_THRESH: float
ARC_STEER_MOVES: dict

# Safety & parallelism globals
SAFETY_ENABLE: bool
SAFE_LIMITS: dict
PARALLELISM_MODE: str  # auto|fixed
MAX_PARALLEL_TRIALS: int

# NLTK globals
NLTK_AUTO_DOWNLOAD: bool
NLTK_DATA_DIR: Path
NLTK_RESOURCES: list

def _as_bool(v: str | bool | None, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def _int(env_key: str, default: int) -> int:
    v = os.getenv(env_key)
    return int(v) if v is not None else int(default)


def _float(env_key: str, default: float) -> float:
    v = os.getenv(env_key)
    return float(v) if v is not None else float(default)


def _str(env_key: str, default: str) -> str:
    v = os.getenv(env_key)
    return v if v is not None else default


def _load_yaml(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


# Initialize globals from env + YAML
STATE_DIR = _str("STATE_DIR", "./state")
CONFIG_YAML = Path(STATE_DIR) / "config.yaml"
RAW_CFG = _load_yaml(CONFIG_YAML) if CONFIG_YAML.exists() else {}
ITERATIONS = _int("ITERATIONS", RAW_CFG.get("globals", {}).get("iterations", 1))

# arXiv
ARXIV_QUERY = _str("ARXIV_QUERY", RAW_CFG.get("arxiv", {}).get("query", "cat:cs.AI"))
ARXIV_CATEGORY = _str("ARXIV_CATEGORY", RAW_CFG.get("arxiv", {}).get("category", "cs.AI"))
ARXIV_MAX_RESULTS = _int("ARXIV_MAX_RESULTS", RAW_CFG.get("arxiv", {}).get("max_results", 25))
ARXIV_MAX_DAYS = _int("ARXIV_MAX_DAYS", RAW_CFG.get("arxiv", {}).get("max_days", 30))
ARXIV_PARSE_PDFS = _as_bool(os.getenv("ARXIV_PARSE_PDFS"), RAW_CFG.get("arxiv", {}).get("parse_pdfs", True))
ARXIV_CACHE_PER_RUN = _as_bool(os.getenv("ARXIV_CACHE_PER_RUN"), RAW_CFG.get("arxiv", {}).get("cache_per_run", False))
KB_MAX_TOKENS_PER_PAPER = _int("KB_MAX_TOKENS_PER_PAPER", RAW_CFG.get("arxiv", {}).get("max_tokens_per_paper", 5000))
ARXIV_PAPERS_FILE = _str("ARXIV_PAPERS_FILE", RAW_CFG.get("arxiv", {}).get("papers_file", "arxiv_papers.json"))
CONCEPTS_FILE = _str("CONCEPTS_FILE", RAW_CFG.get("concepts", {}).get("concepts_file", "concepts.json"))
TRAIN_SUMMARY_FILE = _str("TRAIN_SUMMARY_FILE", RAW_CFG.get("training", {}).get("summary_file", "train_summary.json"))
OBJECTIVE_FILE = _str("OBJECTIVE_FILE", RAW_CFG.get("objective", {}).get("objective_file", "objective.json"))
PROPOSAL_JSON_NAME = _str("PROPOSAL_JSON_NAME", RAW_CFG.get("evolution", {}).get("proposal_file", "proposal.json"))
TRAIN_METRICS_FILE = _str("TRAIN_METRICS_FILE", RAW_CFG.get("training", {}).get("metrics_file", "train_metrics.json"))

# Concepts
SUMMARIZER_TYPE = _str("SUMMARIZER_TYPE", RAW_CFG.get("concepts", {}).get("summarizer_type", "sumy"))
CONCEPTS_MAX_KEYWORDS = _int("CONCEPTS_MAX_KEYWORDS", RAW_CFG.get("concepts", {}).get("max_keywords", 15))
CONCEPTS_SUMMARY_SENTENCES = _int("CONCEPTS_SUMMARY_SENTENCES", RAW_CFG.get("concepts", {}).get("summary_sentences", 5))
SUMMARIZER_LANG = _str("SUMMARIZER_LANG", RAW_CFG.get("concepts", {}).get("language", "english"))
GENE_PATTERNS = RAW_CFG.get("concepts", {}).get(
    "gene_patterns",
    [
        "residual", "skip connection", "attention", "multi-head", "heads", "depth", "width",
        "rmsnorm", "layernorm", "batchnorm", "normalization", "moe", "mixture-of-experts",
        "experts", "adapter", "lora", "sparse", "sparsity", "quant", "quantization",
        "activation", "gelu", "relu", "silu", "swish", "ffn", "mlp", "transformer"
    ],
)

# Model
VOCAB_SIZE = _int("VOCAB_SIZE", RAW_CFG.get("model", {}).get("vocab_size", 32000))
D_MODEL = _int("D_MODEL", RAW_CFG.get("model", {}).get("d_model", 256))
N_HEADS = _int("N_HEADS", RAW_CFG.get("model", {}).get("n_heads", 8))
N_LAYERS_TOKEN = _int("N_LAYERS_TOKEN", RAW_CFG.get("model", {}).get("n_layers_token", 2))
N_LAYERS_SEGMENT = _int("N_LAYERS_SEGMENT", RAW_CFG.get("model", {}).get("n_layers_segment", 2))
SEGMENT_LENGTH = _int("SEGMENT_LENGTH", RAW_CFG.get("model", {}).get("segment_length", 64))
PAD_ID = _int("PAD_ID", RAW_CFG.get("model", {}).get("pad_id", 0))
DROPOUT = _float("DROPOUT", RAW_CFG.get("model", {}).get("dropout", 0.1))
DEVICE = _str("DEVICE", RAW_CFG.get("runtime", {}).get("device", "auto"))
POSENC_MAX_LEN = _int("POSENC_MAX_LEN", RAW_CFG.get("model", {}).get("posenc_max_len", 4096))
FF_MULTIPLIER = _int("FF_MULTIPLIER", RAW_CFG.get("model", {}).get("ff_multiplier", 4))
ACTIVATION = _str("ACTIVATION", RAW_CFG.get("model", {}).get("activation", "gelu"))
POSENC_BASE = _float("POSENC_BASE", RAW_CFG.get("model", {}).get("posenc_base", 10000.0))
SYNTH_TOKEN_MIN = _int("SYNTH_TOKEN_MIN", RAW_CFG.get("training", {}).get("synth_token_min", 1))
FREQ_MIN_WORD_LEN = _int("FREQ_MIN_WORD_LEN", RAW_CFG.get("concepts", {}).get("freq_min_word_len", 4))
NORM_TYPE = _str("NORM_TYPE", RAW_CFG.get("model", {}).get("norm_type", "LayerNorm"))
ENABLE_MOE = _as_bool(os.getenv("ENABLE_MOE"), RAW_CFG.get("model", {}).get("enable_moe", False))
MOE_EXPERTS = _int("MOE_EXPERTS", RAW_CFG.get("model", {}).get("moe_experts", 4))
MOE_TOPK = _int("MOE_TOPK", RAW_CFG.get("model", {}).get("moe_topk", 1))

# ACT
MAX_ACT_STEPS = _int("MAX_ACT_STEPS", RAW_CFG.get("act", {}).get("max_steps", 6))
HALTING_THRESHOLD = _float("HALTING_THRESHOLD", RAW_CFG.get("act", {}).get("halting_threshold", 0.99))

# Training
TRAIN_BATCH_SIZE = _int("TRAIN_BATCH_SIZE", RAW_CFG.get("training", {}).get("batch_size", 8))
TRAIN_SEQ_LEN = _int("TRAIN_SEQ_LEN", RAW_CFG.get("training", {}).get("seq_len", 256))
TRAIN_MAX_STEPS = _int("TRAIN_MAX_STEPS", RAW_CFG.get("training", {}).get("max_steps", 50))
TRAIN_LR = _float("TRAIN_LR", RAW_CFG.get("training", {}).get("lr", 3e-4))
VAL_EVERY_N = _int("VAL_EVERY_N", RAW_CFG.get("training", {}).get("val_every_n", 0))
EARLY_STOP_PATIENCE = _int("EARLY_STOP_PATIENCE", RAW_CFG.get("training", {}).get("early_stop_patience", 5))
EARLY_STOP_MIN_DELTA = _float("EARLY_STOP_MIN_DELTA", RAW_CFG.get("training", {}).get("early_stop_min_delta", 0.001))
TRAIN_MAX_WALLTIME_SEC = _int("TRAIN_MAX_WALLTIME_SEC", RAW_CFG.get("training", {}).get("max_walltime_sec", 0))
TRAIN_USE_AGENT = _as_bool(os.getenv("TRAIN_USE_AGENT"), RAW_CFG.get("training", {}).get("use_agent", True))

# Evolution
EVOLVE_ALWAYS_ACCEPT = _as_bool(os.getenv("EVOLVE_ALWAYS_ACCEPT"), RAW_CFG.get("evolution", {}).get("always_accept", True))
EVOLVE_MAX_CHANGES = _int("EVOLVE_MAX_CHANGES", RAW_CFG.get("evolution", {}).get("max_changes", 2))
EVOLVE_RULES = RAW_CFG.get("evolution", {}).get("rules", {})

# LLM
LLM_ENABLE = _as_bool(os.getenv("LLM_ENABLE"), RAW_CFG.get("llm", {}).get("enable", False))
LLM_API_URL = _str("LLM_API_URL", RAW_CFG.get("llm", {}).get("api_url", "http://host.docker.internal:1234/v1/chat/completions"))
LLM_MODEL = _str("LLM_MODEL", RAW_CFG.get("llm", {}).get("model", "openai/gpt-oss-20b"))
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", RAW_CFG.get("llm", {}).get("temperature", 0.7))
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", RAW_CFG.get("llm", {}).get("max_tokens", 1024))
LLM_TIMEOUT = _int("LLM_TIMEOUT", RAW_CFG.get("llm", {}).get("timeout", 30))
LLM_KEYWORDS_LIMIT = _int("LLM_KEYWORDS_LIMIT", RAW_CFG.get("llm", {}).get("keywords_limit", 200))
LLM_MODE = _str("LLM_MODE", RAW_CFG.get("llm", {}).get("mode", "merge"))  # merge | replace
LLM_SYSTEM_PROMPT = _str(
    "LLM_SYSTEM_PROMPT",
    RAW_CFG.get("llm", {}).get(
        "system_prompt",
        "You propose architecture/training config updates for a hierarchical Transformer with ACT. Output only strict JSON.",
    ),
)
LLM_RAW_FILE = _str("LLM_RAW_FILE", RAW_CFG.get("llm", {}).get("raw_file", "llm_raw.txt"))
LLM_PARSED_FILE = _str("LLM_PARSED_FILE", RAW_CFG.get("llm", {}).get("parsed_file", "llm_parsed.json"))
LLM_ERROR_FILE = _str("LLM_ERROR_FILE", RAW_CFG.get("llm", {}).get("error_file", "llm_error.txt"))
TRAIN_METRICS_FILE = _str("TRAIN_METRICS_FILE", RAW_CFG.get("training", {}).get("metrics_file", "train_metrics.json"))

# Runtime
RUN_ID = _str("RUN_ID", uuid.uuid4().hex[:10])
RUN_DIR = Path(STATE_DIR) / "runs" / RUN_ID
PROPOSALS_DIR = Path(STATE_DIR) / "proposals"
APPLIED_DIR = Path(STATE_DIR) / "applied"
CURRENT_ITER_DIR = ""
ITER_DIR_PREFIX = _str("ITER_DIR_PREFIX", "iter_")
ITER_DIR_PAD = _int("ITER_DIR_PAD", 3)
RUN_DIR.mkdir(parents=True, exist_ok=True)
PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)
APPLIED_DIR.mkdir(parents=True, exist_ok=True)

# Memory/KB
MEMORY_ENABLE = _as_bool(os.getenv("MEMORY_ENABLE"), RAW_CFG.get("memory", {}).get("enable", True))
MEMORY_FILE = Path(_str("MEMORY_FILE", RAW_CFG.get("memory", {}).get("file", str(Path(STATE_DIR) / "knowledge" / "knowledge.yaml"))))
MEMORY_TOPK_RECALL = _int("MEMORY_TOPK_RECALL", RAW_CFG.get("memory", {}).get("topk_recall", 50))

# NLTK
NLTK_AUTO_DOWNLOAD = _as_bool(os.getenv("NLTK_AUTO_DOWNLOAD"), RAW_CFG.get("nltk", {}).get("auto_download", True))
NLTK_DATA_DIR = Path(_str("NLTK_DATA_DIR", RAW_CFG.get("nltk", {}).get("data_dir", str(Path(STATE_DIR) / "nltk_data"))))
NLTK_RESOURCES = RAW_CFG.get("nltk", {}).get("resources", ["stopwords"])

# Decision gating
GATE_ENABLE = _as_bool(os.getenv("GATE_ENABLE"), RAW_CFG.get("gating", {}).get("enable", True))
GATE_MIN_HITS = _int("GATE_MIN_HITS", RAW_CFG.get("gating", {}).get("min_hits", 1))
GATE_REQUIRE_IMPROVEMENT = _as_bool(os.getenv("GATE_REQUIRE_IMPROVEMENT"), RAW_CFG.get("gating", {}).get("require_improvement", False))

# Objective weights
WEIGHTS_MODE = _str("WEIGHTS_MODE", RAW_CFG.get("objective", {}).get("weights_mode", "bandit"))
W_B = _float("W_B", RAW_CFG.get("objective", {}).get("wB", 0.34))
W_S = _float("W_S", RAW_CFG.get("objective", {}).get("wS", 0.33))
W_F = _float("W_F", RAW_CFG.get("objective", {}).get("wF", 0.33))
BANDIT_EPSILON = _float("BANDIT_EPSILON", RAW_CFG.get("objective", {}).get("bandit_epsilon", 0.1))
F_NORM_DIV = _float("F_NORM_DIV", RAW_CFG.get("objective", {}).get("f_norm_div", 1_000_000.0))
OBJ_EPS = _float("OBJ_EPS", RAW_CFG.get("objective", {}).get("eps", 1e-8))
BANDIT_ARMS = RAW_CFG.get("objective", {}).get(
    "bandit_arms",
    [
        {"wB": 0.7, "wS": 0.2, "wF": 0.1},
        {"wB": 0.5, "wS": 0.3, "wF": 0.2},
        {"wB": 0.4, "wS": 0.4, "wF": 0.2},
        {"wB": 0.33, "wS": 0.33, "wF": 0.34},
        {"wB": 0.2, "wS": 0.3, "wF": 0.5},
    ],
)
BANDIT_ALPHA = _float("BANDIT_ALPHA", RAW_CFG.get("objective", {}).get("bandit_alpha", 0.1))
PARETO_MIN_WEIGHT = _float("PARETO_MIN_WEIGHT", RAW_CFG.get("objective", {}).get("pareto_min_weight", 0.1))
RL_GAMMA = _float("RL_GAMMA", RAW_CFG.get("objective", {}).get("rl_gamma", 0.9))
W_A = _float("W_A", RAW_CFG.get("objective", {}).get("wA", 0.0))
ARC_ACC_SCALE = _float("ARC_ACC_SCALE", RAW_CFG.get("objective", {}).get("arc_acc_scale", 1.0))
ARC_ENABLE = _as_bool(os.getenv("ARC_ENABLE"), RAW_CFG.get("arc", {}).get("enable", False))
ARC_DATA_DIR = os.getenv("ARC_DATA_DIR") or RAW_CFG.get("arc", {}).get("data_dir", "./arc-agi")
ARC_MODE = os.getenv("ARC_MODE") or RAW_CFG.get("arc", {}).get("mode", "training")
ARC_MAX_TASKS = _int("ARC_MAX_TASKS", RAW_CFG.get("arc", {}).get("max_tasks", 500))
ARC_SHUFFLE = _as_bool(os.getenv("ARC_SHUFFLE"), RAW_CFG.get("arc", {}).get("shuffle", True))
ARC_TRAIN_SUBDIR = os.getenv("ARC_TRAIN_SUBDIR") or RAW_CFG.get("arc", {}).get("train_subdir", "data/training")
ARC_EVAL_SUBDIR = os.getenv("ARC_EVAL_SUBDIR") or RAW_CFG.get("arc", {}).get("eval_subdir", "data/evaluation")
ARC_COLOR_VOCAB = _int("ARC_COLOR_VOCAB", RAW_CFG.get("arc", {}).get("color_vocab", 10))
ARC_FLATTEN_ORDER = os.getenv("ARC_FLATTEN_ORDER") or RAW_CFG.get("arc", {}).get("flatten_order", "row")
ARC_TOKEN_BASE_ID = _int("ARC_TOKEN_BASE_ID", RAW_CFG.get("arc", {}).get("token_base_id", 1 if PAD_ID == 0 else 0))
_arc_bos_default = RAW_CFG.get("arc", {}).get("bos_id", ARC_TOKEN_BASE_ID + ARC_COLOR_VOCAB)
_arc_sep_default = RAW_CFG.get("arc", {}).get("sep_id", _arc_bos_default + 1)
_arc_eos_default = RAW_CFG.get("arc", {}).get("eos_id", _arc_sep_default + 1)
ARC_BOS_ID = _int("ARC_BOS_ID", _arc_bos_default)
ARC_SEP_ID = _int("ARC_SEP_ID", _arc_sep_default)
ARC_EOS_ID = _int("ARC_EOS_ID", _arc_eos_default)
# Clamp special token IDs into vocab range
_vmax = max(0, VOCAB_SIZE - 1)
ARC_BOS_ID = max(0, min(ARC_BOS_ID, _vmax))
ARC_SEP_ID = max(0, min(ARC_SEP_ID, _vmax))
ARC_EOS_ID = max(0, min(ARC_EOS_ID, _vmax))
ARC_OUTPUT_HEADER = _as_bool(os.getenv("ARC_OUTPUT_HEADER"), RAW_CFG.get("arc", {}).get("output_header", False))
ARC_DIM_MAX = _int("ARC_DIM_MAX", RAW_CFG.get("arc", {}).get("dim_max", 30))
_dim_base_default = RAW_CFG.get("arc", {}).get("dim_token_base_id", ARC_TOKEN_BASE_ID + ARC_COLOR_VOCAB)
ARC_DIM_TOKEN_BASE_ID = _int("ARC_DIM_TOKEN_BASE_ID", _dim_base_default)
ARC_TRIALS = _int("ARC_TRIALS", RAW_CFG.get("arc", {}).get("trials", 2))
ARC_DECODE_MAX_TOKENS = _int("ARC_DECODE_MAX_TOKENS", RAW_CFG.get("arc", {}).get("decode_max_tokens", 256))
ARC_EVAL_AFTER_TRAIN = _as_bool(os.getenv("ARC_EVAL_AFTER_TRAIN"), RAW_CFG.get("arc", {}).get("eval_after_train", False))
ARC_SAMPLING_TAU = _float("ARC_SAMPLING_TAU", RAW_CFG.get("arc", {}).get("sampling_tau", 0.0))
ARC_LOG_PER_TASK = _as_bool(os.getenv("ARC_LOG_PER_TASK"), RAW_CFG.get("arc", {}).get("log_per_task", False))
ARC_TRAIN_INDEX_FILE = os.getenv("ARC_TRAIN_INDEX_FILE") or RAW_CFG.get("arc", {}).get("train_index_file", "training.txt")
ARC_EVAL_INDEX_FILE = os.getenv("ARC_EVAL_INDEX_FILE") or RAW_CFG.get("arc", {}).get("eval_index_file", "evaluation.txt")
ARC_TRAIN_FILE = os.getenv("ARC_TRAIN_FILE") or RAW_CFG.get("arc", {}).get("train_file", "arc-agi_training-challenges.json")
ARC_TRAIN_SOL_FILE = os.getenv("ARC_TRAIN_SOL_FILE") or RAW_CFG.get("arc", {}).get("train_solutions_file", "arc-agi_training-solutions.json")
ARC_EVAL_FILE = os.getenv("ARC_EVAL_FILE") or RAW_CFG.get("arc", {}).get("eval_file", "arc-agi_evaluation-challenges.json")
ARC_EVAL_SOL_FILE = os.getenv("ARC_EVAL_SOL_FILE") or RAW_CFG.get("arc", {}).get("eval_solutions_file", "arc-agi_evaluation-solutions.json")
ARC_TEST_FILE = os.getenv("ARC_TEST_FILE") or RAW_CFG.get("arc", {}).get("test_file", "arc-agi_test-challenges.json")
ARC_SUBMISSION_FILE = os.getenv("ARC_SUBMISSION_FILE") or RAW_CFG.get("arc", {}).get("submission_file", "sample_submission.json")
ARC_USE_TEST_AS_TRAIN = _as_bool(os.getenv("ARC_USE_TEST_AS_TRAIN"), RAW_CFG.get("arc", {}).get("use_test_as_train", True))
ARC_SUBMIT_AFTER_TRAIN = _as_bool(os.getenv("ARC_SUBMIT_AFTER_TRAIN"), RAW_CFG.get("arc", {}).get("submit_after_train", False))
ARC_SUBMISSION_OUT = os.getenv("ARC_SUBMISSION_OUT") or RAW_CFG.get("arc", {}).get("submission_out", "submission.json")

# ARC steering
ARC_STEER_ENABLE = _as_bool(os.getenv("ARC_STEER_ENABLE"), RAW_CFG.get("arc", {}).get("steer", {}).get("enable", True))
ARC_STEER_ACCURACY_THRESH = _float("ARC_STEER_ACCURACY_THRESH", RAW_CFG.get("arc", {}).get("steer", {}).get("accuracy_threshold", 0.0))
ARC_STEER_MOVES = RAW_CFG.get("arc", {}).get("steer", {}).get("moves", {})

# Safety & parallelism
SAFETY_ENABLE = _as_bool(os.getenv("SAFETY_ENABLE"), RAW_CFG.get("safety", {}).get("enable", True))
SAFE_LIMITS = RAW_CFG.get("safety", {}).get("limits", {})
PARALLELISM_MODE = _str("PARALLELISM_MODE", RAW_CFG.get("parallelism", {}).get("mode", "auto"))
MAX_PARALLEL_TRIALS = _int("MAX_PARALLEL_TRIALS", RAW_CFG.get("parallelism", {}).get("max_parallel_trials", 1))


def get_config_dict() -> dict:
    """Return the merged config dictionary reflecting current globals."""
    return {
        "globals": {"iterations": ITERATIONS},
        "paths": {"state_dir": STATE_DIR},
        "arxiv": {
            "query": ARXIV_QUERY,
            "category": ARXIV_CATEGORY,
            "max_results": ARXIV_MAX_RESULTS,
            "max_days": ARXIV_MAX_DAYS,
            "parse_pdfs": ARXIV_PARSE_PDFS,
            "max_tokens_per_paper": KB_MAX_TOKENS_PER_PAPER,
            "cache_per_run": ARXIV_CACHE_PER_RUN,
        },
        "concepts": {
            "summarizer_type": SUMMARIZER_TYPE,
            "max_keywords": CONCEPTS_MAX_KEYWORDS,
            "summary_sentences": CONCEPTS_SUMMARY_SENTENCES,
            "language": SUMMARIZER_LANG,
            "gene_patterns": GENE_PATTERNS,
        },
        "model": {
            "vocab_size": VOCAB_SIZE,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "n_layers_token": N_LAYERS_TOKEN,
            "n_layers_segment": N_LAYERS_SEGMENT,
            "segment_length": SEGMENT_LENGTH,
            "pad_id": PAD_ID,
            "dropout": DROPOUT,
            "posenc_max_len": POSENC_MAX_LEN,
            "ff_multiplier": FF_MULTIPLIER,
            "activation": ACTIVATION,
            "posenc_base": POSENC_BASE,
            "norm_type": NORM_TYPE,
            "enable_moe": ENABLE_MOE,
            "moe_experts": MOE_EXPERTS,
            "moe_topk": MOE_TOPK,
        },
        "act": {
            "max_steps": MAX_ACT_STEPS,
            "halting_threshold": HALTING_THRESHOLD,
        },
        "training": {
            "batch_size": TRAIN_BATCH_SIZE,
            "seq_len": TRAIN_SEQ_LEN,
            "max_steps": TRAIN_MAX_STEPS,
            "lr": TRAIN_LR,
            "synth_token_min": SYNTH_TOKEN_MIN,
            "val_every_n": VAL_EVERY_N,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "early_stop_min_delta": EARLY_STOP_MIN_DELTA,
            "max_walltime_sec": TRAIN_MAX_WALLTIME_SEC,
            "use_agent": TRAIN_USE_AGENT,
        },
        "evolution": {
            "always_accept": EVOLVE_ALWAYS_ACCEPT,
            "max_changes": EVOLVE_MAX_CHANGES,
            "rules": EVOLVE_RULES,
        },
        "memory": {
            "enable": MEMORY_ENABLE,
            "file": str(MEMORY_FILE),
            "topk_recall": MEMORY_TOPK_RECALL,
        },
        "nltk": {
            "auto_download": NLTK_AUTO_DOWNLOAD,
            "data_dir": str(NLTK_DATA_DIR),
            "resources": NLTK_RESOURCES,
        },
        "gating": {
            "enable": GATE_ENABLE,
            "min_hits": GATE_MIN_HITS,
            "require_improvement": GATE_REQUIRE_IMPROVEMENT,
        },
        "objective": {
            "weights_mode": WEIGHTS_MODE,
            "wB": W_B,
            "wS": W_S,
            "wF": W_F,
            "wA": W_A,
            "bandit_epsilon": BANDIT_EPSILON,
            "f_norm_div": F_NORM_DIV,
            "eps": OBJ_EPS,
            "bandit_arms": BANDIT_ARMS,
            "bandit_alpha": BANDIT_ALPHA,
            "pareto_min_weight": PARETO_MIN_WEIGHT,
            "rl_gamma": RL_GAMMA,
            "arc_acc_scale": ARC_ACC_SCALE,
        },
        "arc": {
            "enable": ARC_ENABLE,
            "data_dir": ARC_DATA_DIR,
            "mode": ARC_MODE,
            "max_tasks": ARC_MAX_TASKS,
            "shuffle": ARC_SHUFFLE,
            "train_subdir": ARC_TRAIN_SUBDIR,
            "eval_subdir": ARC_EVAL_SUBDIR,
            "color_vocab": ARC_COLOR_VOCAB,
            "flatten_order": ARC_FLATTEN_ORDER,
            "token_base_id": ARC_TOKEN_BASE_ID,
            "bos_id": ARC_BOS_ID,
            "sep_id": ARC_SEP_ID,
            "eos_id": ARC_EOS_ID,
            "output_header": ARC_OUTPUT_HEADER,
            "dim_max": ARC_DIM_MAX,
            "dim_token_base_id": ARC_DIM_TOKEN_BASE_ID,
            "trials": ARC_TRIALS,
            "decode_max_tokens": ARC_DECODE_MAX_TOKENS,
            "eval_after_train": ARC_EVAL_AFTER_TRAIN,
            "sampling_tau": ARC_SAMPLING_TAU,
            "log_per_task": ARC_LOG_PER_TASK,
            "train_index_file": ARC_TRAIN_INDEX_FILE,
            "eval_index_file": ARC_EVAL_INDEX_FILE,
            "train_file": ARC_TRAIN_FILE,
            "train_solutions_file": ARC_TRAIN_SOL_FILE,
            "eval_file": ARC_EVAL_FILE,
            "eval_solutions_file": ARC_EVAL_SOL_FILE,
            "test_file": ARC_TEST_FILE,
            "submission_file": ARC_SUBMISSION_FILE,
            "use_test_as_train": ARC_USE_TEST_AS_TRAIN,
            "submit_after_train": ARC_SUBMIT_AFTER_TRAIN,
            "submission_out": ARC_SUBMISSION_OUT,
            "steer": {
                "enable": ARC_STEER_ENABLE,
                "accuracy_threshold": ARC_STEER_ACCURACY_THRESH,
                "moves": ARC_STEER_MOVES,
            },
        },
        "llm": {
            "enable": LLM_ENABLE,
            "api_url": LLM_API_URL,
            "model": LLM_MODEL,
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS,
            "timeout": LLM_TIMEOUT,
            "keywords_limit": LLM_KEYWORDS_LIMIT,
            "mode": LLM_MODE,
            "system_prompt": LLM_SYSTEM_PROMPT,
        },
        "runtime": {
            "run_id": RUN_ID,
            "run_dir": str(RUN_DIR),
            "current_iter_dir": CURRENT_ITER_DIR,
            "iter_dir_prefix": ITER_DIR_PREFIX,
            "iter_dir_pad": ITER_DIR_PAD,
            "device": DEVICE,
        },
        "artifacts": {
            "arxiv_papers_file": ARXIV_PAPERS_FILE,
            "concepts_file": CONCEPTS_FILE,
            "train_summary_file": TRAIN_SUMMARY_FILE,
            "objective_file": OBJECTIVE_FILE,
            "proposal_file": PROPOSAL_JSON_NAME,
            "llm_raw_file": LLM_RAW_FILE,
            "llm_parsed_file": LLM_PARSED_FILE,
            "llm_error_file": LLM_ERROR_FILE,
            "train_metrics_file": TRAIN_METRICS_FILE,
        },
        "safety": {
            "enable": SAFETY_ENABLE,
            "limits": SAFE_LIMITS,
        },
        "parallelism": {
            "mode": PARALLELISM_MODE,
            "max_parallel_trials": MAX_PARALLEL_TRIALS,
        },
    }


def save_config(updated: dict) -> None:
    """Persist the updated config to CONFIG_YAML."""
    # Ensure the top-level structure exists in file
    base = _load_yaml(CONFIG_YAML) if CONFIG_YAML.exists() else {}
    base.update(updated)
    _save_yaml(CONFIG_YAML, base)

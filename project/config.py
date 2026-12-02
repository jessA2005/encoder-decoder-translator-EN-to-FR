"""All settings in one place. Change numbers here, not in the other files."""
import os

# --- paths ---
EXT_CACHE = os.getenv(
    "HF_CACHE_DIR",
    "/run/media/yasmeen/799c8a17-287c-46ab-b9f4-a19ad0f9ba74/cache/huggingface"
    if os.path.exists("/run/media/yasmeen/799c8a17-287c-46ab-b9f4-a19ad0f9ba74")
    else os.path.join(OUT_DIR, "hf_cache"),
)
OUT_DIR = "outputs"                      # tokenizers, checkpoints, history, plots go here
HISTORY_PATH = os.path.join(OUT_DIR, "history.json")

def path(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)

# --- data / tokenizer ---
VOCAB_SIZE = 8000
MAX_LEN = 64

# --- model ---
EMBEDDING_DIM = 256
UNITS = 512
DROPOUT = 0.3            # 0.0 = no dropout. Try 0.2 - 0.4

# --- training ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30       
PATIENCE = 3             
TRAIN_EVAL_SUBSET = 500 

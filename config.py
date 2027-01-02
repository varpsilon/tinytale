VOCAB_SIZE = 8192
BLOCK_SIZE = 512
BATCH_SIZE = 8  # global batch (4 per GPU on 2x T4)

N_EMBD = 640
N_HEAD = 10
N_LAYER = 24
DROPOUT = 0.25

LEARNING_RATE = 5e-4
MIN_LR = 5e-5
WARMUP_STEPS = 800
WEIGHT_DECAY = 0.2
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.05
MAX_STEPS = 50000
EVAL_INTERVAL = 250
EVAL_ITERS = 32
SAVE_INTERVAL = 1000
LOG_INTERVAL = 50
EARLY_STOP_PATIENCE = 0  # full 50k-step schedule; set >0 to re-enable

# Generation defaults
GENERATE_MAX_TOKENS = 600
TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.95
REPETITION_PENALTY = 1.1
FREQUENCY_PENALTY = 0.0  # logit -= this per prior occurrence (0 = off)
PRESENCE_PENALTY = 0.0  # logit -= this once per seen token (0 = off)
NO_REPEAT_NGRAM = 0  # ban tokens that would re-emit a seen N-gram (0 = off)
VARIATIONS = 1  # takes per spark; seeds run seed, seed+1, ...

SEED = 42
CHECKPOINT_DIR = "checkpoints_bpe"
TOKENIZER_FILE = "tokenizer/vocab_bpe.json"

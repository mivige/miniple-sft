"""Chat template for SFT (owner: P1). Work in progress: v0.

Convention:
    <|bos|> <|user_start|> U <|user_end|> <|assistant_start|> A <|assistant_end|> ...

TODO (to be decided and documented): loss-mask alignment, system role,
multi-turn loss, sanitization, maximum length.
"""

from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from tokenizer_utils import validate_nanochat_tokenizer

# Frozen course tokenizer (never modified).
TOKENIZER_PATH = Path(__file__).resolve().parent.parent / "baselines" / "validation" / "tokenizer.json"

# Special-token IDs, fixed by the frozen tokenizer.
BOS_ID = 32759
USER_START_ID = 32760
USER_END_ID = 32761
ASSISTANT_START_ID = 32762
ASSISTANT_END_ID = 32763

SPECIAL_TOKENS = {
    "<|bos|>": BOS_ID,
    "<|user_start|>": USER_START_ID,
    "<|user_end|>": USER_END_ID,
    "<|assistant_start|>": ASSISTANT_START_ID,
    "<|assistant_end|>": ASSISTANT_END_ID,
}

# Model context. TODO: agree with P2 whether the limit is len(ids) <= 2048 or <= 2049.
MAX_LEN = 2048


@lru_cache(maxsize=1)
def _load_tokenizer() -> Tokenizer:
    """Load the frozen tokenizer once, verify it, and enable sanitization."""
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    validate_nanochat_tokenizer(tok)

    for text, expected_id in SPECIAL_TOKENS.items():
        actual_id = tok.token_to_id(text)
        if actual_id != expected_id:
            raise RuntimeError(f"{text}: expected id {expected_id}, found {actual_id}")

    # Special-token strings in user/assistant text become plain text, not control tokens.
    tok.encode_special_tokens = True
    return tok

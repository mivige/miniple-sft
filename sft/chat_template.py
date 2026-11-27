"""Chat template for SFT (owner: P1). Version v0.

Public API (frozen contract):
    render(messages) -> (ids, loss_mask)   full conversation, for training
    render_prompt(messages) -> ids         generation prompt, ends with <|assistant_start|>
    fits(ids) -> bool                      length check, used by data preparation

Layout:
    <|bos|> <|user_start|> U1 <|user_end|> <|assistant_start|> A1 <|assistant_end|>
            <|user_start|> U2 <|user_end|> <|assistant_start|> A2 <|assistant_end|> ...
    One <|bos|> per conversation. The frozen tokenizer is not modified.

Loss mask:
    Same length as ids; mask[j] = 1 means ids[j] is a target with loss.
    1 on assistant content and its closing <|assistant_end|> (so the model
    learns to stop), in every assistant turn. 0 on <|bos|>, user turns and
    <|assistant_start|>. With the shift x = ids[:-1], y = ids[1:], the trainer
    uses mask[1:] for y.

Roles:
    "user" and "assistant" must alternate, starting with "user". An optional
    "system" message is allowed only first; it is merged into the first user
    message as system + "\\n\\n" + user. Empty or whitespace-only content is
    rejected. Invalid conversations raise ValueError.

Sanitization:
    Message content is tokenized as plain text (encode_special_tokens=True on a
    private tokenizer instance): a literal "<|assistant_end|>" in the text never
    becomes a control token. Content is otherwise unchanged (no strip/lowercase).

Length:
    Conversations with len(ids) > MAX_LEN (2048) are dropped by the data
    preparation script using fits(); render() itself never truncates.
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

# Model context. len(ids) <= 2048 is the conservative choice: it fits whether
# the trainer feeds ids[:-1] (needs <= 2049) or the full ids (needs <= 2048).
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


def _encode_text(text: str) -> list[int]:
    """Tokenize message content as plain text: no special tokens, content unchanged."""
    return _load_tokenizer().encode(text, add_special_tokens=False).ids


ROLES = ("system", "user", "assistant")


def _validate(messages: list[dict]) -> list[dict]:
    """Check the conversation structure and return a normalized copy.

    - every message is {"role": ..., "content": non-empty str};
    - an optional "system" message is allowed only first and is merged into
      the first user message as system + "\\n\\n" + user (the tokenizer has no
      system token);
    - after the merge, roles alternate user, assistant, user, ... starting with user.
    Raises ValueError otherwise. The input list is never modified.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            raise ValueError(f"message {i}: must be a dict with 'role' and 'content'")
        if msg["role"] not in ROLES:
            raise ValueError(f"message {i}: unknown role {msg['role']!r}")
        if not isinstance(msg["content"], str) or not msg["content"].strip():
            raise ValueError(f"message {i}: content must be a non-empty string")

    out = [{"role": m["role"], "content": m["content"]} for m in messages]

    if out[0]["role"] == "system":
        if len(out) < 2 or out[1]["role"] != "user":
            raise ValueError("a system message must be followed by a user message")
        out[1]["content"] = out[0]["content"] + "\n\n" + out[1]["content"]
        out = out[1:]

    for i, msg in enumerate(out):
        expected = "user" if i % 2 == 0 else "assistant"
        if msg["role"] != expected:
            raise ValueError(f"turn {i}: expected {expected!r}, found {msg['role']!r}")

    return out


def _build(messages: list[dict]) -> tuple[list[int], list[int]]:
    """Render already-validated messages into (ids, mask), mask aligned with ids.

    mask[j] = 1 means ids[j] is a target with loss: assistant content and its
    closing <|assistant_end|>, in every assistant turn. Everything else is 0.
    """
    ids, mask = [BOS_ID], [0]
    for msg in messages:
        text = _encode_text(msg["content"])
        if msg["role"] == "user":
            ids += [USER_START_ID] + text + [USER_END_ID]
            mask += [0] * (len(text) + 2)
        else:
            ids += [ASSISTANT_START_ID]
            mask += [0]
            ids += text + [ASSISTANT_END_ID]
            mask += [1] * (len(text) + 1)
    assert len(ids) == len(mask)
    return ids, mask


def render(messages: list[dict]) -> tuple[list[int], list[int]]:
    """Full conversation for training: returns (ids, loss_mask). Must end with assistant."""
    msgs = _validate(messages)
    if msgs[-1]["role"] != "assistant":
        raise ValueError("render: the conversation must end with an assistant message")
    return _build(msgs)


def render_prompt(messages: list[dict]) -> list[int]:
    """Generation prompt: the conversation so far + <|assistant_start|>. Must end with user.

    By construction it is an exact prefix of render() of the same conversation
    followed by an assistant reply.
    """
    msgs = _validate(messages)
    if msgs[-1]["role"] != "user":
        raise ValueError("render_prompt: the conversation must end with a user message")
    ids, _ = _build(msgs)
    return ids + [ASSISTANT_START_ID]


def fits(ids: list[int]) -> bool:
    """True if a rendered conversation fits the model context (len(ids) <= MAX_LEN)."""
    return len(ids) <= MAX_LEN

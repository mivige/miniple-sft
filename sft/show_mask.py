"""Print decoded loss-mask tables (Markdown) for the PR.

Usage, from the repo root:  python -m sft.show_mask > mask_examples.md
"""
from sft.chat_template import _load_tokenizer, render, render_prompt

EXAMPLES = {
    "Single turn": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "It is 4."},
    ],
    "Multi turn": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "It is 4."},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "6."},
    ],
    "System merged into the first user turn": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Blue."},
    ],
    "Sanitization: special-token strings inside the text": [
        {"role": "user", "content": "What does <|assistant_end|> do?"},
        {"role": "assistant", "content": "It ends a turn."},
    ],
}


def cell(text: str) -> str:
    """Token as a Markdown table cell: repr shows spaces/newlines, '|' must be escaped."""
    return "`" + repr(text).replace("|", "\\|") + "`"


def table(ids: list[int], mask: list[int]) -> str:
    tok = _load_tokenizer()
    rows = ["| pos | id | loss | token |", "|---:|---:|:---:|---|"]
    for j, (i, m) in enumerate(zip(ids, mask)):
        rows.append(f"| {j} | {i} | {'**1**' if m else '0'} | {cell(tok.decode([i], skip_special_tokens=False))} |")
    return "\n".join(rows)


def main() -> None:
    tok = _load_tokenizer()
    for title, conv in EXAMPLES.items():
        ids, mask = render(conv)
        print(f"### {title}\n")
        print(f"{len(ids)} tokens, {sum(mask)} with loss.\n")
        print(table(ids, mask), "\n")
        prompt = render_prompt(conv[:-1])
        print(f"`render_prompt` (first {len(prompt)} ids, exact prefix: {ids[:len(prompt)] == prompt}):\n")
        print("```\n" + tok.decode(prompt, skip_special_tokens=False) + "\n```\n")


if __name__ == "__main__":
    main()

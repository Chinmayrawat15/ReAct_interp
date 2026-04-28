"""
Tokenize each ReAct trace and label every token with the phase it belongs to.

Phase labels used:
    QUESTION, THOUGHT, ACTION, OBSERVATION, ANSWER, OTHER

Strategy:
    1. Split the trace into lines.
    2. Each line starts with a known prefix (e.g. "Thought:"), which tells us the phase.
    3. Tokenize the whole trace with the GPT-2 tokenizer, asking for offset_mapping
       (character start/end of each token).
    4. For each token, use its character start to look up which line it is in,
       and assign that line's phase.

Output: data/tokens.jsonl, one JSON per trace with text, token_ids, phase_labels.
"""

import json
from pathlib import Path

from transformers import GPT2TokenizerFast

# The six phase labels we'll use throughout the project.
PHASES = ["QUESTION", "THOUGHT", "ACTION", "OBSERVATION", "ANSWER", "OTHER"]

# Prefix at the start of a line -> phase name.
PREFIX_TO_PHASE = {
    "Question:": "QUESTION",
    "Thought:": "THOUGHT",
    "Action:": "ACTION",
    "Observation:": "OBSERVATION",
    "Answer:": "ANSWER",
}


def phase_for_line(line: str) -> str:
    """Return the phase label for a single line of trace text."""
    for prefix, phase in PREFIX_TO_PHASE.items():
        if line.startswith(prefix):
            return phase
    return "OTHER"


def label_tokens(text: str, tokenizer) -> tuple[list[int], list[str], list[bool]]:
    """
    Tokenize `text` and assign a phase label to each token, plus a flag for
    whether the token is part of the line's phase prefix (e.g. "Thought:").

    Returns:
        token_ids:       list[int]  of length n_tokens
        phase_labels:    list[str]  of length n_tokens
        is_prefix_token: list[bool] of length n_tokens
            True if the token's characters fall inside the "Thought:" /
            "Action:" / ... marker at the start of its line. These tokens
            directly encode the phase in their identity and are the trivial
            signal a probe can latch onto -- we later report accuracy with
            and without them.
    """
    # Figure out the phase of each line, its char range, and the char range
    # occupied by the phase prefix inside that line.
    line_ranges = []    # list of (start_char, end_char, phase, prefix_end_char)
    pos = 0
    for line in text.split("\n"):
        phase = phase_for_line(line)
        prefix_len = 0
        for prefix, p in PREFIX_TO_PHASE.items():
            if line.startswith(prefix):
                prefix_len = len(prefix)
                break
        line_ranges.append((pos, pos + len(line), phase, pos + prefix_len))
        pos += len(line) + 1  # +1 for the '\n' we split on

    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    token_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]

    phase_labels = []
    is_prefix_token = []
    for start_char, end_char in offsets:
        token_phase = "OTHER"
        prefix_flag = False
        for (ls, le, phase, prefix_end) in line_ranges:
            if ls <= start_char < le:
                token_phase = phase
                # "Prefix token" = any token whose start char lies in the
                # phase-marker portion of the line (e.g. "Thought:" or "Action:").
                if start_char < prefix_end:
                    prefix_flag = True
                break
        phase_labels.append(token_phase)
        is_prefix_token.append(prefix_flag)

    return token_ids, phase_labels, is_prefix_token


def main():
    project_root = Path(__file__).resolve().parents[1]
    traces_path = project_root / "data" / "traces.jsonl"
    out_path = project_root / "data" / "tokens.jsonl"

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    n_total = 0
    n_prefix = 0
    phase_counts = {p: 0 for p in PHASES}

    with traces_path.open() as f_in, out_path.open("w") as f_out:
        for line in f_in:
            record = json.loads(line)
            text = record["text"]
            token_ids, phase_labels, is_prefix_token = label_tokens(text, tokenizer)

            n_total += len(token_ids)
            n_prefix += sum(is_prefix_token)
            for p in phase_labels:
                phase_counts[p] += 1

            f_out.write(json.dumps({
                "id": record["id"],
                "text": text,
                "token_ids": token_ids,
                "phase_labels": phase_labels,
                "is_prefix_token": is_prefix_token,
            }) + "\n")

    print(f"Wrote {out_path}")
    print(f"Total tokens across all traces: {n_total}")
    print(f"  of which prefix-marker tokens: {n_prefix} "
          f"({100 * n_prefix / n_total:.1f}%)")
    print("Tokens per phase:")
    for phase, count in phase_counts.items():
        print(f"  {phase:12s} {count:5d}  ({100 * count / n_total:5.1f}%)")


if __name__ == "__main__":
    main()

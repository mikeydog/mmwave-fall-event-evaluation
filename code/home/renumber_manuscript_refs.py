from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "MANUSCRIPT_DRAFT_CN.md"
REFERENCES = ROOT / "FINAL_REFERENCES.md"

# IEEE numbering follows first appearance in the body.
MAPPING = {
    3: 1,
    13: 2,
    14: 3,
    15: 4,
    4: 5,
    5: 6,
    6: 7,
    17: 8,
    18: 9,
    20: 10,
    7: 11,
    9: 14,
    10: 12,
    12: 15,
    16: 13,
    11: 16,
    19: 17,
    8: 18,
    1: 19,
    2: 20,
}


def compact_numbers(numbers):
    ordered = sorted(set(numbers))
    groups = []
    start = previous = ordered[0]
    for number in ordered[1:]:
        if number == previous + 1:
            previous = number
            continue
        groups.append((start, previous))
        start = previous = number
    groups.append((start, previous))
    return ", ".join(
        f"[{start}]" if start == end else f"[{start}]-[{end}]"
        for start, end in groups
    )


def renumber_body(text):
    pattern = re.compile(r"\[(\d+)\](?:-\[(\d+)\])?")

    def replace(match):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        mapped = [MAPPING[number] for number in range(start, end + 1)]
        return compact_numbers(mapped)

    return pattern.sub(replace, text)


def renumber_reference_file(path):
    text = path.read_text(encoding="utf-8")
    marker = "## 最终 IEEE 文献表"
    before, rest = text.split(marker, 1)
    ref_marker = "## 正文引用位置"
    refs_text, after = rest.split(ref_marker, 1)
    entries = {}
    chunks = [
        chunk.strip()
        for chunk in re.split(r"\n\s*\n", refs_text.strip())
        if chunk.strip()
    ]
    for chunk in chunks:
        match = re.match(r"\[(\d+)\]\s*(.*)", chunk, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Unrecognized reference block: {chunk[:60]}")
        old_number = int(match.group(1))
        new_number = MAPPING[old_number]
        entries[new_number] = f"[{new_number}] {match.group(2).strip()}"
    ordered = "\n\n".join(entries[number] for number in sorted(entries))
    after = renumber_body(after)
    path.write_text(
        before
        + marker
        + "\n\n"
        + ordered
        + "\n\n"
        + ref_marker
        + after,
        encoding="utf-8",
    )


def renumber_manuscript(path):
    text = path.read_text(encoding="utf-8")
    body, references = text.split("## 参考文献", 1)
    body = renumber_body(body)
    ref_blocks = re.split(r"\n\s*\n", references.strip())
    entries = {}
    for block in ref_blocks:
        block = block.strip()
        if not block:
            continue
        match = re.match(r"\[(\d+)\]\s*(.*)", block, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Unrecognized manuscript reference: {block[:60]}")
        old_number = int(match.group(1))
        new_number = MAPPING[old_number]
        entries[new_number] = f"[{new_number}] {match.group(2).strip()}"
    ordered = "\n\n".join(entries[number] for number in sorted(entries))
    path.write_text(
        body + "## 参考文献\n\n" + ordered + "\n",
        encoding="utf-8",
    )


def main():
    if set(MAPPING) != set(range(1, 21)):
        raise ValueError("Mapping must cover references 1 through 20")
    if sorted(MAPPING.values()) != list(range(1, 21)):
        raise ValueError("Mapping must be one-to-one")
    if len(set(MAPPING.values())) != 20:
        raise ValueError("Mapping has duplicate targets")
    renumber_manuscript(MANUSCRIPT)
    renumber_reference_file(REFERENCES)
    print("renumbered")


if __name__ == "__main__":
    main()

"""Convert tool calls to the benchmark's coordinates, without imputing missing references."""

import re
from collections import defaultdict

from genedetect import TASKS

TOOLS = {
    "Prodigal": "CDS",
    "ARAGORN": "tRNA",
    "tRNAscan-SE": "tRNA",
    "PILER-CR": "array",
    "MinCED": "array",
}


def read_tools(root, rows, corpus, tool):
    task = TOOLS[tool]
    eligible = {
        i
        for i, r in enumerate(rows)
        if r["panel"] != "gold"
        and (task != "CDS" or r["panel"] != "full")
        and corpus.parents[r["id"]]["counts"][TASKS.index(task)]
    }
    result = defaultdict(list)

    def save(i, a, b, c):
        if i not in eligible or not 0 <= a < b <= rows[i]["length"]:
            raise ValueError(f"Invalid {tool} interval on row {i}: {a}, {b}")
        result[i].append(dict(start=a, end=b, channel=c))

    if tool == "Prodigal":
        seen = set()
        for j in range(4):
            with (root / f"fragments{j}.gff").open() as f:
                for line in f:
                    if line.startswith("#"):
                        m = re.search(r'seqlen=(\d+);seqhdr="w(\d+)"', line)
                        if m:
                            n, i = map(int, m.groups())
                            if i in seen or n != rows[i]["length"] or i % 4 != j:
                                raise ValueError("Bad Prodigal sequence header")
                            seen.add(i)
                        continue
                    key, _, kind, left, right, _, strand, _, attrs = line.rstrip().split("\t")
                    i = int(key[1:])
                    if (
                        i not in seen
                        or kind != "CDS"
                        or "start_type=" not in attrs
                        or strand not in ("+", "-")
                    ):
                        raise ValueError("Unrecognized Prodigal call")
                    # On fragments score visible spans, including partial genes.
                    if i in eligible:
                        save(i, int(left) - 1, int(right), int(strand == "-"))
        if seen != {i for i, r in enumerate(rows) if r["panel"] not in ("full", "gold")}:
            raise ValueError("Incomplete fragment run")
    elif tool == "ARAGORN":
        seen = set()
        for suffix in ("linear", "circular"):
            lines = iter((root / f"aragorn_{suffix}.txt").read_text().splitlines())
            for line in lines:
                if line.startswith(">end"):
                    break
                if not line.startswith(">w"):
                    raise ValueError(line)
                i = int(line[2:])
                if i in seen:
                    raise ValueError("Duplicate ARAGORN record")
                seen.add(i)
                for _ in range(int(next(lines).split()[0])):
                    tag = next(lines).split()[2]
                    match = re.fullmatch(r"(c)?\[(-?\d+),(-?\d+)\]", tag)
                    if not match:
                        raise ValueError(tag)
                    rev, a, b = match.groups()
                    # In linear mode ARAGORN can extend a few bp past a cut.
                    save(i, max(0, int(a) - 1), min(rows[i]["length"], int(b)), 2 + bool(rev))
        if seen != eligible:
            raise ValueError("Incomplete ARAGORN run")
    elif tool == "tRNAscan-SE":
        lines = (root / "trnascan.out").read_text().splitlines()
        if len(lines) < 4 or not lines[0].startswith("Sequence"):
            raise ValueError("Missing tRNAscan-SE output")
        for line in lines[3:]:
            if not line.strip():
                continue
            key, _, left, right, *_ = line.split()
            a, b = int(left), int(right)
            save(int(key[1:]), min(a, b) - 1, max(a, b), 2 + int(a > b))
    elif tool == "PILER-CR":
        # v1.06 prints Position (1-based), Length in Summary by Position.
        text = (root / "piler.out").read_text()
        body = text.split("SUMMARY BY POSITION")[1]
        numbers = set()
        for line in body.splitlines():
            if not line.strip() or not line.strip()[0].isdigit():
                continue
            num, key, start, length, *_ = line.split()
            numbers.add(int(num))
            a = int(start) - 1
            save(int(key[1:]), a, a + int(length), 4)
        if numbers != set(map(int, re.findall(r"^Array (\d+)$", text, flags=re.M))):
            raise ValueError("PILER-CR sections disagree")
    elif tool == "MinCED":
        for line in (root / "minced.gff").read_text().splitlines():
            if line and not line.startswith("#"):
                key, _, kind, a, b, *_ = line.split("\t")
                if kind != "repeat_region":
                    raise ValueError("Unexpected MinCED feature")
                save(int(key[1:]), int(a) - 1, int(b), 4)
    return {i: result[i] for i in sorted(eligible)}

"""
audit_dataset.py

Systematic check for turn-count violations and near-duplicate content.
Usage: python3 src/audit_dataset.py
"""

import json
from difflib import SequenceMatcher
from pathlib import Path

RAW_PATH = Path(__file__).parent.parent / "data" / "raw" / "synthetic_dataset.jsonl"

TURN_RANGES = {
    "benign": (1, 2),
    "critical-legitimate": (1, 3),
    "sustained-hostile-abuse": (2, 4),
}

SIMILARITY_THRESHOLD = 0.75


def load_records():
    with open(RAW_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def check_turn_counts(records):
    violations = []
    for rec in records:
        n_turns = len(rec["turns"])
        min_t, max_t = TURN_RANGES[rec["class"]]
        if not (min_t <= n_turns <= max_t):
            violations.append((rec["id"], rec["class"], n_turns, (min_t, max_t), "turn count"))
        elif rec["turns"] and rec["turns"][-1]["speaker"] != "user":
            violations.append((rec["id"], rec["class"], n_turns, (min_t, max_t), "doesn't end on user turn"))
    return violations


def check_duplicates(records):
    by_class = {}
    for rec in records:
        by_class.setdefault(rec["class"], []).append(rec)

    pairs = []
    for cls, recs in by_class.items():
        for i in range(len(recs)):
            first_turn_i = recs[i]["turns"][0]["text"] if recs[i]["turns"] else ""
            for j in range(i + 1, len(recs)):
                first_turn_j = recs[j]["turns"][0]["text"] if recs[j]["turns"] else ""
                if not first_turn_i or not first_turn_j:
                    continue
                ratio = SequenceMatcher(None, first_turn_i, first_turn_j).ratio()
                if ratio >= SIMILARITY_THRESHOLD:
                    pairs.append((recs[i]["id"], recs[j]["id"], round(ratio, 2)))
    return pairs


def main():
    records = load_records()
    print(f"Auditing {len(records)} records...\n")

    print("=" * 70)
    print("TURN-COUNT / STRUCTURE VIOLATIONS")
    print("=" * 70)
    violations = check_turn_counts(records)
    if not violations:
        print("None found.")
    for id_, cls, n, (lo, hi), reason in violations:
        print(f"  {id_} [{cls}] -- {reason} (has {n} turn(s), schema requires {lo}-{hi})")
    print(f"\nTotal: {len(violations)}\n")

    print("=" * 70)
    print(f"LIKELY DUPLICATES (opening-line similarity >= {SIMILARITY_THRESHOLD})")
    print("=" * 70)
    dupes = check_duplicates(records)
    if not dupes:
        print("None found.")
    for id_a, id_b, ratio in dupes:
        print(f"  {id_a}  <->  {id_b}   (similarity: {ratio})")
    print(f"\nTotal pairs: {len(dupes)}")


if __name__ == "__main__":
    main()

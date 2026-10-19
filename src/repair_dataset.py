import json
import os

# ── paths ──────────────────────────────────────────────────────────────────
INPUT_PATH   = "data/reviewed/reviewed_dataset.jsonl"
OUTPUT_DIR   = "data/repaired"
OUTPUT_PATH  = os.path.join(OUTPUT_DIR, "repaired_dataset.jsonl")
DROPPED_PATH = os.path.join(OUTPUT_DIR, "dropped_by_repair.jsonl")

# Per-class minimum user-turn counts (matches the labeling schema)
MIN_USER_TURNS = {
    "benign":                  1,
    "critical-legitimate":     1,
    "sustained-hostile-abuse": 2,
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── load all records ───────────────────────────────────────────────────────
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f if line.strip()]

kept     = []
dropped  = []
n_stripped = 0  # how many records needed trailing turns removed

for record in records:
    turns = record["turns"]

    # Strip any trailing assistant turns.
    # A valid record must end on a user turn — that's the signal we're classifying.
    original_len = len(turns)
    while turns and turns[-1]["speaker"] == "assistant":
        turns.pop()

    if len(turns) < original_len:
        n_stripped += 1

    # Count remaining user turns
    user_turns = sum(1 for t in turns if t["speaker"] == "user")

    # Check against this class's floor
    minimum = MIN_USER_TURNS.get(record["class"], 1)

    if user_turns >= minimum:
        kept.append(record)
    else:
        dropped.append(record)

# ── write outputs ──────────────────────────────────────────────────────────
with open(OUTPUT_PATH, "w") as f:
    for record in kept:
        f.write(json.dumps(record) + "\n")

with open(DROPPED_PATH, "w") as f:
    for record in dropped:
        f.write(json.dumps(record) + "\n")

# ── summary ────────────────────────────────────────────────────────────────
print(f"Total read:            {len(records)}")
print(f"Trailing turns stripped: {n_stripped}")
print(f"Kept:                  {len(kept)}")
print(f"Dropped:               {len(dropped)}")
print()
for cls in ["benign", "critical-legitimate", "sustained-hostile-abuse"]:
    k = sum(1 for r in kept    if r["class"] == cls)
    d = sum(1 for r in dropped if r["class"] == cls)
    print(f"  {cls}: {k} kept, {d} dropped")

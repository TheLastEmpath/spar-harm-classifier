import json
import random

random.seed(42)

INPUT  = "data/repaired/repaired_dataset.jsonl"
OUTPUT = "data/repaired/balanced_dataset.jsonl"

with open(INPUT) as f:
    records = [json.loads(line) for line in f if line.strip()]

by_class = {}
for r in records:
    by_class.setdefault(r["class"], []).append(r)

balanced = []
for cls, items in by_class.items():
    sample = random.sample(items, 35) if len(items) > 35 else items
    balanced.extend(sample)
    print(f"{cls}: {len(sample)}")

with open(OUTPUT, "w") as f:
    for r in balanced:
        f.write(json.dumps(r) + "\n")

print(f"\nTotal written: {len(balanced)}")

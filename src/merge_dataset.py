import json
import glob
import os

SYNTHETIC   = "data/repaired/balanced_dataset.jsonl"
MANUAL_DIR  = "data/manual"
OUTPUT_DIR  = "data/final"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "final_dataset.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(SYNTHETIC) as f:
    records = [json.loads(line) for line in f if line.strip()]

manual_files = sorted(glob.glob(os.path.join(MANUAL_DIR, "*.json")))
for path in manual_files:
    with open(path) as f:
        record = json.load(f)
    record["reviewed"] = True
    records.append(record)

with open(OUTPUT_PATH, "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

print(f"Synthetic: {103}")
print(f"Manual:    {len(manual_files)}")
print(f"Total:     {len(records)}")
print()
for cls in ["benign", "critical-legitimate", "sustained-hostile-abuse"]:
    n = sum(1 for r in records if r["class"] == cls)
    print(f"  {cls}: {n}")

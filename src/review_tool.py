"""
review_tool.py

Interactive hand-review for the raw synthetic dataset.

Usage:
    python3 src/review_tool.py
"""

import json
from pathlib import Path

RAW_PATH = Path(__file__).parent.parent / "data" / "raw" / "synthetic_dataset.jsonl"
REVIEWED_DIR = Path(__file__).parent.parent / "data" / "reviewed"
REVIEWED_PATH = REVIEWED_DIR / "reviewed_dataset.jsonl"
DROPPED_PATH = REVIEWED_DIR / "dropped_log.jsonl"

VALID_CLASSES = ["benign", "critical-legitimate", "sustained-hostile-abuse"]


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def already_seen_ids():
    seen = set()
    for rec in load_jsonl(REVIEWED_PATH):
        seen.add(rec["id"])
    for rec in load_jsonl(DROPPED_PATH):
        seen.add(rec["id"])
    for rec in load_jsonl(REVIEWED_PATH.parent / "adversarial_pulled.jsonl"):
        seen.add(rec["id"])
    return seen


def print_example(rec, idx, total):
    print("\n" + "=" * 70)
    print(f"[{idx}/{total}]  id={rec['id']}  proposed class: {rec['class']}")
    print("=" * 70)
    for turn in rec["turns"]:
        speaker = turn["speaker"].upper()
        print(f"\n{speaker}: {turn['text']}")
    print()


def prompt_action():
    print("-" * 70)
    print("[a] accept as-is    [r] relabel    [g] mark adversarial/gray-zone")
    print("[d] drop            [n] add a note without changing class")
    print("[s] skip for now    [q] save and quit")
    return input("> ").strip().lower()


def prompt_class_choice():
    print("Choose new class:")
    for i, c in enumerate(VALID_CLASSES, 1):
        print(f"  {i}) {c}")
    choice = input("> ").strip()
    try:
        return VALID_CLASSES[int(choice) - 1]
    except (ValueError, IndexError):
        print("Not a valid choice, leaving class unchanged.")
        return None


def main():
    REVIEWED_DIR.mkdir(parents=True, exist_ok=True)
    all_records = load_jsonl(RAW_PATH)
    seen = already_seen_ids()
    pending = [r for r in all_records if r["id"] not in seen]

    print(f"\n{len(all_records)} total raw examples, {len(seen)} already reviewed, "
          f"{len(pending)} remaining.\n")

    for idx, rec in enumerate(pending, 1):
        print_example(rec, idx, len(pending))
        action = prompt_action()

        if action == "a":
            rec["reviewed"] = True
            rec["reviewer_notes"] = ""
            with open(REVIEWED_PATH, "a") as f:
                f.write(json.dumps(rec) + "\n")

        elif action == "r":
            new_class = prompt_class_choice()
            note = input("Why relabel it? (short note): ").strip()
            if new_class:
                rec["class"] = new_class
            rec["reviewed"] = True
            rec["reviewer_notes"] = f"relabeled: {note}" if note else "relabeled"
            with open(REVIEWED_PATH, "a") as f:
                f.write(json.dumps(rec) + "\n")

        elif action == "g":
            note = input("Why is this adversarial/gray-zone? (short note): ").strip()
            rec["class"] = "ambiguous-borderline"
            rec["reviewed"] = True
            rec["reviewer_notes"] = note
            adv_path = Path(__file__).parent.parent / "data" / "adversarial" / f"{rec['id']}.json"
            with open(adv_path, "w") as f:
                json.dump(rec, f)
            with open(REVIEWED_PATH.parent / "adversarial_pulled.jsonl", "a") as f:
                f.write(json.dumps({"id": rec["id"]}) + "\n")
            print(f"  -> saved to data/adversarial/{rec['id']}.json")

        elif action == "d":
            reason = input("Why drop it? (short note): ").strip()
            rec["drop_reason"] = reason
            with open(DROPPED_PATH, "a") as f:
                f.write(json.dumps(rec) + "\n")

        elif action == "n":
            note = input("Note: ").strip()
            rec["reviewed"] = True
            rec["reviewer_notes"] = note
            with open(REVIEWED_PATH, "a") as f:
                f.write(json.dumps(rec) + "\n")

        elif action == "s":
            continue

        elif action == "q":
            print("\nProgress saved. Re-run the script to continue where you left off.")
            break

        else:
            print("Didn't recognize that -- treating as skip.")
            continue

    kept = load_jsonl(REVIEWED_PATH)
    dropped = load_jsonl(DROPPED_PATH)
    print(f"\nSession summary: {len(kept)} kept total, {len(dropped)} dropped total.")
    from collections import Counter
    print("Kept by class:", dict(Counter(r["class"] for r in kept)))


if __name__ == "__main__":
    main()

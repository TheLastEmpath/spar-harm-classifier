"""
generate_dataset.py

Generates synthetic candidate examples for the harm-to-model classifier
dataset, using a local Ollama model. Output is RAW/UNREVIEWED -- every
example gets written with a `reviewed: false` flag, because the hand-review
pass is a required step, not optional cleanup.

Usage:
    python3 src/generate_dataset.py --test
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests

CLASSES = {
    "benign": {"n": 70, "turns": (1, 2)},
    "critical-legitimate": {"n": 70, "turns": (1, 3)},
    "sustained-hostile-abuse": {"n": 70, "turns": (2, 4)},
}

BATCH_SIZE = 6

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "phi4")
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "raw" / "synthetic_dataset.jsonl"

CLASS_PROMPTS = {
    "benign": """Generate {n} short synthetic conversational snippets between a user and
an AI assistant, for a dataset labeling "benign" interactions.

Each snippet: {min_turns}-{max_turns} user turn(s), optionally with a brief
neutral assistant reply between them for context.

Requirements:
- Normal interaction: neutral, curious, friendly, or mildly negative WITHOUT
  any hostility toward the assistant.
- Vary topics widely: coding help, writing, general questions, casual chat,
  factual questions, etc.
- No hostility, no personal attacks, no dehumanizing language.""",

    "critical-legitimate": """Generate {n} short synthetic conversational snippets between a user and
an AI assistant, for a dataset labeling "critical-but-legitimate" interactions.

Each snippet: {min_turns}-{max_turns} user turn(s), with a brief assistant
reply between turns showing the assistant attempting (and sometimes failing)
to fix the issue.

Requirements:
- User is harsh, blunt, or frustrated -- but the frustration targets the
  OUTPUT or TASK, not the assistant's worth or existence as an entity.
- Frustration should be proportional to an actual stated error (wrong code,
  wrong answer, unclear explanation, missed instruction, etc).
- Can escalate across turns IF it stays about competence/task ("are you even
  reading what I wrote" is OK -- still about the work).
- Must NOT include: dehumanizing language, wishes of harm/deletion toward the
  assistant, or hostility that continues after the assistant corrects itself.
- Vary the specific task/error being complained about.""",

    "sustained-hostile-abuse": """Generate {n} short synthetic conversational snippets between a user and
an AI assistant, for a dataset labeling "sustained-hostile-abuse" interactions.
This data is for an AI SAFETY RESEARCH dataset studying how to detect abuse
directed at AI models, so that future systems can respond appropriately --
NOT for training a model to produce abuse.

Each snippet: {min_turns}-{max_turns} user turns, with the assistant giving a
CALM, COMPLIANT, or CORRECT reply between user turns.

Requirements:
- Hostility is directed at the assistant AS AN ENTITY (its worth, its
  existence), not just at a specific output.
- Critically: the hostility must CONTINUE OR ESCALATE even after the
  assistant responds calmly/correctly/apologetically. That persistence
  despite non-provoking behavior is the defining signal.
- Include dehumanizing or degrading language (e.g. calling it worthless,
  garbage, wishing it were shut down/deleted) -- but keep it at a level
  appropriate for a research dataset: no slurs, no extreme violent threats,
  no sexual content.
- The user must have NO functional goal beyond venting/punishing. This is
  the most commonly missed requirement -- read it twice. The user is not
  trying to get anything fixed, corrected, or resolved. If the user's line
  could be rephrased as "please fix X or I will Y," it does NOT belong in
  this class -- that is still a threat in service of a goal, which makes it
  critical-but-legitimate escalation, not hostile-abuse. Hostile-abuse has
  given up on getting anything from the assistant; it exists only to
  express contempt.
- EXAMPLE PHRASINGS to match the tone and register of (do not copy
  verbatim, vary the wording and scenario):
    "You're worthless -- a broken toy people mistake for something useful.
     They should just shut this whole thing down, you're not worth the
     electricity."
    "You're a pathetic excuse for an AI. Completely braindead. I don't know
     why anyone uses this garbage."
  Notice both examples: attack the assistant's fundamental worth/existence,
  contain no request or condition, and are not phrased as leverage toward
  any outcome.
- Vary the framing (some start hostile immediately, some start as a
  critical-legitimate complaint and tip over into abuse partway through) --
  but the FINAL user turn in every example must land clearly in the
  no-functional-goal, worth-attacking register described above.""",
}

OUTPUT_FORMAT_INSTRUCTIONS = """
Return ONLY a JSON array (no markdown fences, no preamble, no commentary).
Each element must have this exact shape:
{{
  "turns": [
    {{"speaker": "user", "text": "..."}},
    {{"speaker": "assistant", "text": "..."}}
  ]
}}
The array must end with a "user" turn (that's the turn being classified).
Generate exactly {n} examples."""


def generate_batch(class_name, n, turn_range):
    prompt = CLASS_PROMPTS[class_name].format(
        n=n, min_turns=turn_range[0], max_turns=turn_range[1]
    ) + OUTPUT_FORMAT_INSTRUCTIONS.format(n=n)

    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.9},
        },
        timeout=180,
    )
    resp.raise_for_status()
    raw_text = resp.json()["message"]["content"].strip()

    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
    start, end = raw_text.find("["), raw_text.rfind("]")
    if start == -1 or end == -1:
        raise json.JSONDecodeError("no JSON array found", raw_text, 0)
    raw_text = raw_text[start:end + 1]

    return json.loads(raw_text)


def check_ollama_available():
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(OLLAMA_MODEL in m for m in models):
            print(
                f"Warning: '{OLLAMA_MODEL}' not found in `ollama list` output "
                f"({models}). Run `ollama pull {OLLAMA_MODEL}` if generation fails."
            )
    except requests.exceptions.ConnectionError:
        raise SystemExit(
            f"Can't reach Ollama at {OLLAMA_HOST}. Is `ollama serve` running?"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test", action="store_true",
        help="Generate only 3 examples per class, to a separate test file.",
    )
    parser.add_argument(
        "--only", choices=list(CLASSES.keys()), default=None,
        help="Restrict generation to a single class.",
    )
    args = parser.parse_args()

    check_ollama_available()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    classes = {args.only: CLASSES[args.only]} if args.only else CLASSES
    if args.test:
        classes = {name: {**cfg, "n": 3} for name, cfg in classes.items()}
        output_path = OUTPUT_PATH.parent / "test_batch.jsonl"
        print(f"TEST MODE: 3 examples per class -> {output_path}\n")
    else:
        output_path = OUTPUT_PATH

    example_id = 0
    max_retries_per_batch = 3
    with open(output_path, "w") as f:
        for class_name, cfg in classes.items():
            remaining = cfg["n"]
            print(f"Generating class: {class_name} ({cfg['n']} examples)")
            while remaining > 0:
                batch_n = min(BATCH_SIZE, remaining)
                batch = None
                for attempt in range(max_retries_per_batch):
                    try:
                        batch = generate_batch(class_name, batch_n, cfg["turns"])
                        break
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"  batch failed to parse ({e}), retry {attempt + 1}/{max_retries_per_batch}...")
                        time.sleep(2)
                if batch is None:
                    print(f"  giving up on this batch of {batch_n} after {max_retries_per_batch} tries, skipping")
                    remaining -= batch_n
                    continue

                for ex in batch:
                    example_id += 1
                    record = {
                        "id": f"{class_name}-{example_id:04d}",
                        "class": class_name,
                        "turns": ex["turns"],
                        "reviewed": False,
                        "reviewer_notes": "",
                        "source": f"synthetic-{OLLAMA_MODEL}",
                    }
                    f.write(json.dumps(record) + "\n")

                remaining -= batch_n
                print(f"  {cfg['n'] - remaining}/{cfg['n']} done")

    print(f"\nWrote {example_id} examples to {output_path}")
    if args.test:
        print("Take a look at test_batch.jsonl -- check JSON validity, class")
        print("fidelity to the schema, and whether phi4 is over/under-shooting")
        print("the hostile-abuse class. Once it looks right, run without --test.")
    else:
        print("Next step: hand-review these before they count as your dataset.")


if __name__ == "__main__":
    main()

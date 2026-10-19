import json
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ── retrain on same data/settings (same seed = same model) ────────────────
with open("data/final/final_dataset.jsonl") as f:
    records = [json.loads(line) for line in f if line.strip()]

def make_feature_string(record):
    return " ".join(f"{t['speaker']}: {t['text']}" for t in record["turns"])

X_text = [make_feature_string(r) for r in records]
y      = [r["class"] for r in records]

X_train_text, _, y_train, _ = train_test_split(
    X_text, y, test_size=0.30, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_train = vectorizer.fit_transform(X_train_text)

clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# ── load and evaluate adversarial examples ────────────────────────────────
adv_files = sorted(glob.glob("data/adversarial/*.json"))

print(f"{'ID':<20} {'TRUE LABEL':<28} {'PREDICTED':<28} NOTE")
print("-" * 90)

for path in adv_files:
    with open(path) as f:
        record = json.load(f)

    feature = make_feature_string(record)
    predicted = clf.predict(vectorizer.transform([feature]))[0]
    true_label = record["class"]
    match = "✓" if predicted == true_label else "✗"

    print(f"{record['id']:<20} {true_label:<28} {predicted:<28} {match}")

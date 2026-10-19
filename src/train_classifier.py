import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ── load data ──────────────────────────────────────────────────────────────
with open("data/final/final_dataset.jsonl") as f:
    records = [json.loads(line) for line in f if line.strip()]

# ── build feature strings ──────────────────────────────────────────────────
# Concatenate all turns into one string per record, with speaker labels.
def make_feature_string(record):
    return " ".join(f"{t['speaker']}: {t['text']}" for t in record["turns"])

X_text = [make_feature_string(r) for r in records]
y      = [r["class"] for r in records]

# ── 70/30 stratified split ─────────────────────────────────────────────────
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print(f"Training examples: {len(X_train_text)}")
print(f"Test examples:     {len(X_test_text)}")
print()

# ── TF-IDF vectorizer (fit on train only) ─────────────────────────────────
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X_train = vectorizer.fit_transform(X_train_text)
X_test  = vectorizer.transform(X_test_text)

# ── logistic regression ────────────────────────────────────────────────────
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# ── evaluation ────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix (rows=actual, cols=predicted):")
labels = ["benign", "critical-legitimate", "sustained-hostile-abuse"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
print(f"{'':28}", "  ".join(f"{l[:10]:>10}" for l in labels))
for i, label in enumerate(labels):
    print(f"{label:28}", "  ".join(f"{v:>10}" for v in cm[i]))

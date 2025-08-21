# Sentiment Analysis on Movie Reviews (Rotten Tomatoes)

Classical NLP pipeline using TF‑IDF features + linear models (Logistic Regression / LinearSVC), with a clean, reproducible setup and a general blueprint you can reuse for any supervised text‑classification task.

---

## 🔭 Overview
- **Goal:** Predict sentiment labels (0–4) for short phrases from movie reviews.
- **Category:** *Supervised Text Classification* (multiclass sentiment analysis).
- **Approach:** Preprocess → TF‑IDF vectorize → Train linear classifier → Evaluate → (optional) Predict on test set.
- **Baseline result (your run):** `Validation Accuracy ≈ 0.6273`. Class 2 (neutral) is dominant; use macro‑F1 for fairer evaluation.

---

## 📦 Dataset
- Source: Rotten Tomatoes (Kaggle). Two TSV files are used:
  - `train.tsv`: `PhraseId, SentenceId, Phrase, Sentiment`
  - `test.tsv`:  `PhraseId, SentenceId, Phrase`
- Labels: `0=negative, 1=somewhat negative, 2=neutral, 3=somewhat positive, 4=positive`.

> Note: `SentenceId` groups phrases belonging to the same sentence. Not required for this baseline.

---

## 🗂 Project Structure
```
.
├── train.tsv
├── test.tsv
├── exploration.ipynb
├── README.md
└── requirements.txt
```

---

## 🧰 Environment & Requirements
- Python **3.10–3.12**
- Recommended packages:
  ```text
  pandas
  scikit-learn
  nltk  # optional; only if you use NLTK tokenization/stemming
  ``

**Install**
```bash
pip install -r requirements.txt
# or
pip install pandas scikit-learn nltk
```

**If using NLTK tokenization/stemming** (optional):
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')  # required in newer NLTK versions
```

> Prefer to avoid NLTK? You can use `TfidfVectorizer`’s built‑in tokenizer + stopwords and skip the downloads entirely.

---

## 🧹 Preprocessing
**Option A — Minimal (recommended for baselines):**
Let `TfidfVectorizer` handle lowercasing, tokenization, and stopwords.

**Option B — Custom clean + stemming (what this repo includes):**
- Lowercase
- Remove non‑letters
- Tokenize
- Remove stopwords (keep negations `no/not/nor`)
- Stem (Porter)

Example (Python):
```python
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))
for neg in ('not', 'no', 'nor'):  # keep negations
    stop_words.discard(neg)

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = word_tokenize(text)
    processed = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(processed)

# Apply to dataset columns (expects Phrase column)
train_df['clean'] = train_df['Phrase'].apply(preprocess_text)
```

---

## 🔡 Vectorization (TF‑IDF)
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Using the preprocessed text column; you can also use raw `Phrase` for Option A
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),  # unigrams + bigrams (captures "not good")
    lowercase=True,
)

X = vectorizer.fit_transform(train_df['clean'])
y = train_df['Sentiment']
```

---

## 🏋️‍♂️ Training & Evaluation
```python
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

clf = LogisticRegression(max_iter=300)
clf.fit(X_train, y_train)

pred = clf.predict(X_val)
print('Validation Accuracy:', accuracy_score(y_val, pred))
print(classification_report(y_val, pred))
```

**Your baseline**: `Validation Accuracy ≈ 0.6273`. Because class `2` (neutral) dominates, also track **macro‑F1**.

---

## 🧪 Model Comparisons (drop‑in)
```python
# 1) Naive Bayes
from sklearn.naive_bayes import MultinomialNB
nb = MultinomialNB().fit(X_train, y_train)
print('NB acc:', (nb.predict(X_val) == y_val).mean())

# 2) Linear SVM (often best among classical models)
from sklearn.svm import LinearSVC
svm = LinearSVC().fit(X_train, y_train)
print('LinearSVC acc:', (svm.predict(X_val) == y_val).mean())

# 3) Random Forest (usually weaker on sparse TF‑IDF)
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(X_train, y_train)
print('RF acc:', (rf.predict(X_val) == y_val).mean())
```

**Expectations:**
- Logistic Regression: strong baseline
- **LinearSVC:** typically best with TF‑IDF on this task
- Naive Bayes: very fast, slightly worse than LR/SVM on nuanced text
- Random Forest: not ideal for high‑dimensional sparse data

**Quick knobs to try:**
- `ngram_range=(1,3)`
- `max_features=20_000`
- `class_weight='balanced'` in LR / SVM
- Character n‑grams via `analyzer='char_wb', ngram_range=(3,5)` as an additional feature set

---

## 📤 Inference on test.tsv & Submission (optional)
```python
# Vectorize test with the SAME fitted vectorizer
X_test = vectorizer.transform(test_df['clean'])

y_test_pred = svm.predict(X_test)  # or clf.predict(...)

# Create submission file
sub = test_df[['PhraseId']].copy()
sub['Sentiment'] = y_test_pred
sub.to_csv('outputs/submissions/submission.csv', index=False)
```

---

## 🧪 Diagnostics & Error Analysis (recommended)
- **Confusion matrix** and **per‑class metrics (macro‑F1)**
- Inspect **top features per class** (LR/SVM coefficients) to validate learned signals
- Slice analysis: short phrases vs long phrases, negations, intensifiers ("very", "extremely")
- Manually review misclassifications to refine preprocessing or features

---

## 🗺 Roadmap / Upgrades
1. **Swap to LinearSVC** → quick accuracy bump
2. **Hyperparameter search** (`C`, `max_features`, `ngram_range`, `min_df`, `class_weight`)
3. **Ensembles**: blend LR + LinearSVC
4. **Embeddings**: Upgrade to **DistilBERT/BERT** (transformers) → big lift in macro‑F1
5. **Data augmentation** (back‑translation, EDA) if classes 0/4 are scarce
6. **Robustness**: char n‑grams + word n‑grams to catch misspellings

---

## 📎 Attribution
- Dataset © original providers (see Kaggle page for license/terms).

---

## 📜 License
This repository contains code for educational/research purposes. Respect the dataset’s original license and Kaggle’s terms of use.


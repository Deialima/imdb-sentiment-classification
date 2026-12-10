# 🎬 IMDB — Movie Review Sentiment Classification

Automatically detecting negative movie reviews for the Film Junky Union community, with a target of **F1 ≥ 0.85** on the test set.

## 📁 Data

- **47,331 IMDB reviews**, almost perfectly balanced: 23,715 negative / 23,616 positive
- Pre-split into train (23,796) and test (23,535), with the same class balance in both
- EDA covers class balance, reviews per year, rating distribution and review length (similar across polarities — no length bias)

## 🛠️ Approach

- Text normalization: lowercase, HTML/punctuation removal
- Reusable evaluation procedure reporting Accuracy, F1, APS and ROC AUC on train and test
- Four models over TF-IDF features, plus a dummy baseline (F1 = 0):
  1. TF-IDF (unigrams, stop words removed) + Logistic Regression
  2. TF-IDF (unigrams + bigrams) + Logistic Regression — bigrams capture negations like "not good"
  3. TF-IDF + LightGBM
  4. TF-IDF + Multinomial Naive Bayes

## 📈 Results (test set)

| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.88 | 0.88 | 0.95 |
| **TF-IDF (1–2 grams) + Logistic Regression** | **0.90** | **0.90** | **0.96** |
| TF-IDF + LightGBM | 0.87 | 0.87 | 0.95 |
| TF-IDF + Naive Bayes | 0.83 | 0.83 | 0.92 |

The bigram model wins and clears the F1 ≥ 0.85 target with margin.

## 🔍 Beyond the Test Set

The models were also run on 8 hand-written reviews. Probabilities were less extreme and less consistent than on the official test set — short texts, sarcasm, negations and out-of-vocabulary streaming-era words ("binge") all reduce TF-IDF confidence. The notebook discusses why strong in-distribution performance does not guarantee the same on out-of-distribution text.

## 🧰 Technologies

Python · pandas · NumPy · scikit-learn · LightGBM · NLTK · Seaborn · Matplotlib · Jupyter Notebook

## 👩‍💻 Author

**Andreia Medeiros Lima** — [GitHub](https://github.com/Deialima) · [LinkedIn](https://www.linkedin.com/in/andreia-m-lima)

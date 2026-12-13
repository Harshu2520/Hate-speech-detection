# Hate Speech Detection on Twitter

A machine learning notebook that classifies tweets as **hate speech**, **offensive language**, or **neither**, using NLTK preprocessing, Bag-of-Words features and a Decision Tree classifier.

> **Content warning:** the dataset and notebook outputs contain slurs, profanity and other offensive language.

## Overview

Hate speech and ordinary profanity often share the same vocabulary, which makes them hard to tell apart. This project builds a simple baseline for that three-class problem.

## Dataset

The notebook uses a file named `twitter.csv.zip` with 24,783 labelled tweets. Its format matches the dataset from Davidson et al., [*Automated Hate Speech Detection and the Problem of Offensive Language*](https://github.com/t-davidson/hate-speech-and-offensive-language) (2017).

| Class | Label | Tweets | Share |
|---|---|---|---|
| 0 | Hate speech | 1,430 | 5.8% |
| 1 | Offensive language | 19,190 | 77.4% |
| 2 | Neither | 4,163 | 16.8% |

The data is heavily imbalanced, with very few hate speech examples.

## Pipeline

1. **Cleaning:** lowercasing, removal of bracketed text, HTML tags, punctuation and words containing digits
2. **Stopword removal:** NLTK English stopwords
3. **Stemming:** Snowball stemmer
4. **Vectorization:** `CountVectorizer` (26,005 features)
5. **Split:** 67% train, 33% test (`random_state=42`)
6. **Model:** `DecisionTreeClassifier` with default settings

## Results

Test set of 8,179 tweets. Overall accuracy is **86.7%** and macro F1 is **0.68**. Always predicting "offensive language" would score 77.5%.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Hate speech | 0.32 | 0.35 | 0.33 | 465 |
| Offensive language | 0.92 | 0.92 | 0.92 | 6,335 |
| Neither | 0.81 | 0.78 | 0.79 | 1,379 |

Confusion matrix (rows are true labels, columns are predictions):

| | Hate | Neither | Offensive |
|---|---|---|---|
| **Hate** | 161 | 35 | 269 |
| **Neither** | 78 | 1076 | 225 |
| **Offensive** | 262 | 220 | 5853 |

The model handles offensive language well but **finds only about one in three hate speech tweets**, most often mistaking them for offensive language. It is a learning baseline and is not suitable for real content moderation.

## Getting Started

### Requirements

```bash
pip install numpy pandas nltk scikit-learn seaborn matplotlib jupyter
```

### Run

1. Clone the repository.
2. Download the dataset and save it as `twitter.csv.zip`.
3. Open `Hate_Speech_Detection.ipynb` in Jupyter or Google Colab.
4. Update the dataset path if needed (the default is `/content/twitter.csv.zip`, for Colab).
5. Run the cells in order.

### Predict on new text

After running the notebook:

```python
sample = "your text here"
features = cv.transform([clean_data(sample)])
print(dt.predict(features)[0])
```

## Limitations

- Class imbalance is not handled.
- Bag-of-Words ignores word order and context.
- The URL-removal pattern does not match standard `http://` or `https://` links.
- The vectorizer is fitted on the full dataset before the train/test split.
- The tree has no fixed `random_state`, so results can vary slightly between runs.
- English only.

## Future Work

- Add class weighting and a stratified split
- Try TF-IDF with Logistic Regression or a linear SVM
- Fine-tune a transformer such as BERT
- Report macro F1 and use cross-validation

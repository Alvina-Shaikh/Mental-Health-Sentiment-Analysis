#

import pandas as pd
import string
import nltk
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==========================================
# 1. LOAD AND CLEAN DATASET
# ==========================================

df = pd.read_csv("dataset/Emotion_Sentiment_DataSet.csv")

print("Rows before cleaning:", len(df))

# Remove missing values
df = df.dropna(subset=["Text", "Emotion"])

# Clean text
df["Text"] = df["Text"].astype(str).str.strip()

df = df[df["Text"] != ""]
df = df[df["Text"].str.lower() != "#name?"]

# Remove duplicate text-emotion combinations
df = df.drop_duplicates(subset=["Text", "Emotion"])

# Remove conflicting emotion labels
label_counts = df.groupby("Text")["Emotion"].nunique()

conflicting_texts = label_counts[label_counts > 1].index

df = df[~df["Text"].isin(conflicting_texts)]

# Reset index
df = df.reset_index(drop=True)

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# Save cleaned dataset
df.to_csv("dataset/cleaned_dataset.csv", index=False)

print("Cleaned rows:", len(df))

print("\nEmotion Distribution:")
print(df["Emotion"].value_counts())


# ==========================================
# 2. TEXT NORMALIZATION
# ==========================================

# Convert text to lowercase
df["Text"] = df["Text"].str.lower()

# Remove punctuation
df["Text"] = df["Text"].str.translate(
    str.maketrans("", "", string.punctuation)
)

# Remove duplicate text after normalization
df = df.drop_duplicates(subset=["Text"], keep="first")

df = df.reset_index(drop=True)


# ==========================================
# 3. TOKENIZATION
# ==========================================

nltk.download("punkt_tab")

df["Tokens"] = df["Text"].apply(word_tokenize)


# ==========================================
# 4. NO STOPWORD REMOVAL
# ==========================================

# Stopwords are NOT removed.
# Words such as I, am, is, the, not, no and never are preserved.


# ==========================================
# 5. NO LEMMATIZATION
# ==========================================

# Lemmatization is NOT applied.
# Original word forms are preserved.
# Example: feeling, feels, felt remain unchanged.


# ==========================================
# 6. PREPARE PROCESSED TEXT
# ==========================================

df["Processed_Text"] = df["Tokens"].apply(
    lambda words: " ".join(words)
)

# Save new dataset
df.to_csv(
    "dataset/processed_dataset_no_stop_lemma.csv",
    index=False
)

print("\nNew processed dataset saved.")

print("Dataset Shape:", df.shape)


# ==========================================
# 7. TRAIN-TEST SPLIT
# ==========================================

X = df["Processed_Text"]

y = df["Emotion"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train_text.shape)
print("Testing Data:", X_test_text.shape)


# ==========================================
# 8. TF-IDF VECTORIZATION
# ==========================================

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train = tfidf.fit_transform(X_train_text)

X_test = tfidf.transform(X_test_text)

print("\nTraining TF-IDF Shape:", X_train.shape)
print("Testing TF-IDF Shape:", X_test.shape)


# ==========================================
# 9. LOGISTIC REGRESSION
# ==========================================

lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)


# ==========================================
# 10. NAIVE BAYES
# ==========================================

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_predictions = nb_model.predict(X_test)


# ==========================================
# 11. LINEAR SVC
# ==========================================

svm_model = LinearSVC(
    class_weight="balanced"
)

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)


# ==========================================
# 12. MODEL COMPARISON
# ==========================================

models_results = {
    "Logistic Regression": lr_predictions,
    "Naive Bayes": nb_predictions,
    "Linear SVC": svm_predictions
}

print("\n========== MODEL COMPARISON ==========")

for model_name, predictions in models_results.items():

    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    print("\nModel:", model_name)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("Weighted F1-Score:", round(f1 * 100, 2), "%")


# ==========================================
# 13. FINAL MODEL EVALUATION
# ==========================================

print("\nLINEAR SVC CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        svm_predictions,
        zero_division=0
    )
)


# ==========================================
# 14. LINEAR SVC CONFUSION MATRIX
# ==========================================

cm_svm = confusion_matrix(y_test, svm_predictions)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm_svm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=svm_model.classes_,
    yticklabels=svm_model.classes_
)

plt.title("Linear SVC - Confusion Matrix")

plt.xlabel("Predicted Emotion")

plt.ylabel("Actual Emotion")

plt.xticks(rotation=45)

plt.yticks(rotation=0)

plt.tight_layout()

plt.show()


# ==========================================
# 15. SAVE FINAL MODEL
# ==========================================

joblib.dump(
    svm_model,
    "dataset/final_emotion_model.pkl"
)

joblib.dump(
    tfidf,
    "dataset/tfidf_vectorizer.pkl"
)

print("\nFinal Model Saved Successfully!")

print("Selected Model: Linear SVC")

print("Vectorizer: TF-IDF")

print("Preprocessing: No Stopword Removal, No Lemmatization")

# Mental Health Sentiment Analysis

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to classify text into 10 different emotion categories.

## Objectives
- Analyze text data using NLP techniques.
- Preprocess textual data.
- Extract features using TF-IDF.
- Train and compare multiple Machine Learning models.
- Predict emotions from user-provided sentences.

## Emotion Categories
1. Depression
2. Normal
3. Anger
4. Fun
5. Happiness
6. Hate
7. Love
8. Sadness
9. Surprise
10. Worry

## Technologies Used
- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Models
- Logistic Regression
- Naive Bayes
- Linear Support Vector Classifier (Linear SVC)

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 95.06% |
| Naive Bayes | 76.65% |
| Linear SVC | 95.52% |

**Selected Model:** Linear SVC

**Feature Extraction:** TF-IDF

## How to Run

1. Activate the virtual environment.
2. Install the required dependencies.
3. Run the training script:

   `python main.py`

4. Run the prediction system:

   `python predict.py`

## Project Structure

- `main.py` – Data preprocessing, model training and evaluation.
- `predict.py` – Emotion prediction system.
- `dataset/` – Original dataset, processed dataset and saved model files.

## Disclaimer
This project is developed for educational and research purposes. It is not a clinical mental-health diagnostic system.
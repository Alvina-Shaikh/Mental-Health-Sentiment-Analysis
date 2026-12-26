


from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import string
from nltk.tokenize import word_tokenize

app = FastAPI(
    title="Mental Health Sentiment Analysis API",
    description="Emotion and Sentiment Prediction",
    version="1.0"
)

model = joblib.load("dataset/final_emotion_model.pkl")
tfidf = joblib.load("dataset/tfidf_vectorizer.pkl")


def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    return " ".join(tokens)


# Emotion to sentiment mapping
def get_sentiment(emotion):

    positive_emotions = ["happiness", "love", "fun"]

    negative_emotions = [
        "Depression", "sadness", "anger", "hate", "worry"
    ]

    if emotion in positive_emotions:
        return "Positive"

    elif emotion in negative_emotions:
        return "Negative"

    else:
        return "Neutral"


class TextInput(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "Mental Health Sentiment Analysis API is running!"
    }


@app.post("/predict")
def predict_emotion(data: TextInput):

    processed_text = preprocess_text(data.text)

    text_vector = tfidf.transform([processed_text])

    prediction = model.predict(text_vector)

    emotion = prediction[0]

    sentiment = get_sentiment(emotion)

    return {
        "input_text": data.text,
        "processed_text": processed_text,
        "predicted_emotion": emotion,
        "predicted_sentiment": sentiment
    }

    
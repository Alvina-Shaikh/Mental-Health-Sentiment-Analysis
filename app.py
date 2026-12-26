

import streamlit as st
import requests

# Page Configuration
st.set_page_config(
    page_title="Mental Health Sentiment Analysis",
    page_icon="💙",
    layout="centered"
)

# App Title
st.title("💙 Mental Health Sentiment Analysis")

st.write(
    "Enter a sentence below to predict its sentiment and emotion using Machine Learning."
)

st.info(
    "This application provides educational predictions and general wellbeing suggestions. "
    "It is not a medical diagnosis."
)

# Text Input
user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I feel happy and excited today..."
)

# Predict Button
if st.button("Analyze Text"):

    if user_text.strip() == "":
        st.warning("Please enter some text first.")

    else:
        try:
            response = requests.post(
                "http://api:8000/predict",
                json={"text": user_text}
            )

            if response.status_code == 200:

                result = response.json()

                emotion = result["predicted_emotion"]
                sentiment = result["predicted_sentiment"]

                # Sentiment Result
                st.subheader("📊 Sentiment Analysis")

                if sentiment == "Positive":
                    st.success(f"Predicted Sentiment: {sentiment}")

                elif sentiment == "Negative":
                    st.error(f"Predicted Sentiment: {sentiment}")

                else:
                    st.info(f"Predicted Sentiment: {sentiment}")

                # Emotion Result
                st.subheader("💙 Emotion Analysis")
                st.write(f"Predicted Emotion: **{emotion}**")

                # Support Suggestions
                suggestions = {
                    "Depression": "Consider talking to a trusted person or a qualified mental health professional. You deserve support.",
                    "Normal": "Your text appears to express a normal emotional state. Keep taking care of your wellbeing.",
                    "anger": "Try taking a calm break and expressing your feelings constructively.",
                    "fun": "Enjoy your positive experience and share it with people you care about.",
                    "happiness": "Keep enjoying the things that bring you happiness.",
                    "hate": "Take some time to understand your feelings and consider expressing them calmly.",
                    "love": "Appreciate the positive connections and care in your life.",
                    "sadness": "Talk to someone you trust and give yourself time to process your feelings.",
                    "surprise": "Take a moment to understand and reflect on what surprised you.",
                    "worry": "Try breaking your concerns into manageable steps and consider talking to someone you trust."
                }

                st.subheader("💡 Wellbeing Suggestions")
                st.write(suggestions.get(emotion, "Take care of your emotional wellbeing."))

                # Processed Text
                with st.expander("View Processed Text"):
                    st.write(result["processed_text"])

            else:
                st.error("Prediction failed. Please check the API.")

        except requests.exceptions.ConnectionError:
            st.error("API is not running. Please start the FastAPI server.")


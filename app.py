import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import tf_keras as keras

st.set_page_config(
    page_title="IMDB Sentiment Classifier",
    page_icon="🎬",
    layout="centered",
)

MODEL_PATH = os.path.join("models", "imdb_sentiment_model")


@st.cache_resource
def load_model():
    return keras.models.load_model(
        MODEL_PATH,
        custom_objects={"KerasLayer": hub.KerasLayer},
    )


def main():
    st.title("🎬 IMDB Movie Review Sentiment Classifier")
    st.caption(
        "Binary sentiment classification powered by TensorFlow Hub "
        "(`gnews-swivel-20dim` embeddings) + Dense Neural Network"
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Please run `python train.py` first."
        )
        return

    model = load_model()

    st.subheader("Enter a Movie Review")
    sample_option = st.selectbox(
        "Or pick a quick sample review:",
        [
            "-- Custom Review --",
            "An excellent movie that I enjoyed a lot! The acting and direction were brilliant.",
            "This is the worst movie I have ever seen. Complete waste of time.",
            "The cinematography was decent, but the storyline dragged on and felt boring.",
        ],
    )

    default_text = "" if sample_option == "-- Custom Review --" else sample_option
    review_text = st.text_area(
        "Movie Review Text",
        value=default_text,
        height=140,
        placeholder="Type or paste a movie review here...",
    )

    if st.button("Analyze Sentiment", type="primary"):
        cleaned = review_text.strip()
        if not cleaned:
            st.warning("Please enter a movie review before analyzing.")
            return

        with st.spinner("Analyzing sentiment..."):
            raw_score = float(model.predict([cleaned], verbose=0)[0][0])

        is_positive = raw_score >= 0.5
        confidence = raw_score if is_positive else (1.0 - raw_score)
        label = "POSITIVE" if is_positive else "NEGATIVE"

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted Sentiment", label)
        with col2:
            st.metric("Confidence", f"{confidence * 100:.2f}%")

        st.progress(raw_score)
        st.caption(
            f"Positive Probability Score: `{raw_score:.4f}` (Threshold: `0.50`)"
        )

        if is_positive:
            st.success("The model classifies this review as **Positive**.")
        else:
            st.error("The model classifies this review as **Negative**.")


if __name__ == "__main__":
    main()
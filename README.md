# IMDB Movie Review Sentiment Classifier

A binary sentiment classification web application built with **TensorFlow 2.x**, **TensorFlow Hub (`gnews-swivel-20dim`)**, and **Streamlit**. It classifies movie reviews as **Positive** or **Negative** along with a confidence score and probability indicator.

---

## Live Demo Screenshots

| Positive Review Prediction | Negative Review Prediction |
| :---: | :---: |
| <img src="positive_demo.png" alt="Positive Sentiment Prediction" width="400"/> | <img src="negative_demo.png" alt="Negative Sentiment Prediction" width="400"/> |
| **Predicted:** `POSITIVE` • **Confidence:** `99.07%` • **Score:** `0.9907` | **Predicted:** `NEGATIVE` • **Confidence:** `98.86%` • **Score:** `0.0114` |

---

## Model Performance & Training

- **Dataset:** IMDB Movie Reviews (`tensorflow_datasets`)
- **Data Split (Fixed):** 80% Train (`20,000`), 20% Validation (`5,000`), Separate Test Set (`25,000`)
- **Architecture:** `gnews-swivel-20dim` Embedding Layer -> `Dense(16, relu)` -> `Dense(1, sigmoid)`
- **Total Parameters:** `400,373` (`1.53 MB`)
- **Test Accuracy:** **`87.12%`**
- **Test Loss:** **`0.3177`**

![Training and Validation History](models/training_history.png)

---

## Project Structure

```text
imdb-sentiment-classifier/
├── models/
│   ├── imdb_sentiment_model/     # Saved TensorFlow SavedModel artifacts
│   └── training_history.png      # Accuracy & loss curves
├── .gitignore
├── app.py                        # Streamlit web application
├── negative_demo.png             # Negative review prediction screenshot
├── positive_demo.png             # Positive review prediction screenshot
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
└── train.py                      # Local training & evaluation script
```

---

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone [https://github.com/tharusha0010/imdb-sentiment-classifier.git](https://github.com/tharusha0010/imdb-sentiment-classifier.git)
   cd imdb-sentiment-classifier
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows PowerShell
   venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model (optional — trained model is included)**
   ```bash
   python train.py
   ```

5. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## Compatibility Notes
- Uses `TF_USE_LEGACY_KERAS="1"` (`tf-keras`) for TensorFlow Hub `KerasLayer` compatibility with TensorFlow 2.22+.
- Pins `setuptools<81` and includes `importlib_resources` for `tensorflow_hub` and `tensorflow_datasets`.

---

## Author
**Tharusha Ariyarathna** — [GitHub](https://github.com/tharusha0010)
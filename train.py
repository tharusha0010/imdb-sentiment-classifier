import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_hub as hub
import tf_keras as keras

def main():
    print(f"TensorFlow version: {tf.__version__}")
    os.makedirs("models", exist_ok=True)

    # 1. Load IMDB Reviews dataset (fixed split: 80% train, 20% val, separate test)
    print("Loading IMDB reviews dataset...")
    (train_data, validation_data, test_data), info = tfds.load(
        name="imdb_reviews",
        split=["train[:80%]", "train[80%:]", "test"],
        as_supervised=True,
        with_info=True,
    )

    # 2. Build model with TensorFlow Hub pre-trained text embeddings
    print("Loading pre-trained gnews-swivel-20dim layer from TF Hub...")
    embedding_url = "https://tfhub.dev/google/nnlm-en-dim50/2"
    # Using the exact gnews-swivel-20dim model from the notebook:
    embedding_url = "https://www.kaggle.com/models/google/gnews-swivel/TensorFlow2/tf2-preview-20dim/1"

    hub_layer = hub.KerasLayer(
        embedding_url,
        input_shape=[],
        dtype=tf.string,
        trainable=True,
    )

    model = keras.Sequential([
        hub_layer,
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.summary()

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    # 3. Train model
    print("\nStarting training...")
    history = model.fit(
        train_data.shuffle(10000).batch(512),
        epochs=20,
        validation_data=validation_data.batch(512),
        verbose=1,
    )

    # 4. Evaluate on unseen test set
    print("\nEvaluating on test set...")
    results = model.evaluate(test_data.batch(512), verbose=2)
    for name, value in zip(model.metrics_names, results):
        print(f"Test {name}: {value:.4f}")

    # 5. Save the trained model (SavedModel format for TF Hub compatibility)
    model_path = os.path.join("models", "imdb_sentiment_model")
    model.save(model_path, save_format="tf")
    print(f"\nModel saved to: {model_path}")

    # 6. Plot and save training curves
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plot_path = os.path.join("models", "training_history.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    print(f"Training history plot saved to: {plot_path}")

    # 7. Quick sanity check predictions
    sample_reviews = [
        "This is the worst movie I have ever seen",
        "An excellent movie that I enjoyed a lot",
        "how can one make such a horrible movie? there is no story, acting direction everything is very poor",
    ]
    preds = model.predict(sample_reviews)
    print("\nSample Predictions:")
    for review, score in zip(sample_reviews, preds):
        label = "POSITIVE" if score[0] >= 0.5 else "NEGATIVE"
        print(f"  [{label} | {score[0]:.4f}] -> {review}")

if __name__ == "__main__":
    main()
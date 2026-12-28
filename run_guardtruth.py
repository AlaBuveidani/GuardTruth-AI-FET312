import json
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

SEEDS = (42, 123, 999)
MAX_TOKENS = 256


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def clean_text(text):
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"\bWASHINGTON\s*\(Reuters\)\s*-", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_data():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    extracted = RAW_DIR / "extracted"
    fake = pd.read_csv(extracted / "Fake.csv")
    true = pd.read_csv(extracted / "True.csv")

    fake["label"] = 0
    true["label"] = 1
    data = pd.concat([fake, true], ignore_index=True)
    data["text"] = (
        data["title"].fillna("").astype(str)
        + " "
        + data["text"].fillna("").astype(str)
    ).map(clean_text)
    data = data.drop_duplicates(subset=["text"])
    data = data[data["text"].str.len() > 0].copy()

    train, remainder = train_test_split(
        data,
        test_size=0.30,
        random_state=42,
        stratify=data["label"],
    )
    validation, test = train_test_split(
        remainder,
        test_size=0.50,
        random_state=42,
        stratify=remainder["label"],
    )

    for name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        frame[["text", "label"]].to_csv(
            PROCESSED_DIR / f"{name}.csv", index=False
        )

    print(
        json.dumps(
            {
                "merged_rows": len(data),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(test),
                "train_class_counts": train["label"].value_counts().sort_index().to_dict(),
            },
            indent=2,
        )
    )
    return train, validation, test


def metrics_row(model_name, seed, y_true, y_pred):
    return {
        "model": model_name,
        "seed": seed,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, path, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "True"],
        yticklabels=["Fake", "True"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def run_baselines(train, validation, test):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    x_train = train["text"]
    y_train = train["label"]
    x_test = test["text"]
    y_test = test["label"]

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(x_train, y_train)
    majority_pred = majority.predict(x_test)
    majority_row = metrics_row(
        "Majority Class", "N/A", y_test, majority_pred
    )

    logistic = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    logistic.fit(x_train, y_train)
    logistic_pred = logistic.predict(x_test)
    logistic_row = metrics_row(
        "TF-IDF + Logistic Regression", 42, y_test, logistic_pred
    )

    rows = [majority_row, logistic_row]
    pd.DataFrame(rows).to_csv(
        METRICS_DIR / "baseline_results.csv", index=False
    )
    save_confusion_matrix(
        y_test,
        logistic_pred,
        FIGURES_DIR / "baseline_confusion_matrix.png",
        "Baseline: TF-IDF + Logistic Regression",
    )
    (RESULTS_DIR / "baseline_classification_report.txt").write_text(
        classification_report(
            y_test,
            logistic_pred,
            target_names=["Fake", "True"],
            digits=4,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(rows).to_string(index=False))


def build_model(vocab_size):
    model = Sequential(
        [
            Embedding(vocab_size, 100, input_length=MAX_TOKENS),
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            LSTM(64),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_model_a(train, validation, test):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    tokenizer = Tokenizer(num_words=50000, oov_token="<OOV>")
    tokenizer.fit_on_texts(train["text"])

    def encode(series):
        return pad_sequences(
            tokenizer.texts_to_sequences(series),
            maxlen=MAX_TOKENS,
            padding="post",
            truncating="post",
        )

    x_train = encode(train["text"])
    x_validation = encode(validation["text"])
    x_test = encode(test["text"])
    y_train = train["label"].to_numpy()
    y_validation = validation["label"].to_numpy()
    y_test = test["label"].to_numpy()

    history_for_plot = {}
    for seed in SEEDS:
        set_seed(seed)
        model = build_model(min(50000, len(tokenizer.word_index) + 1))
        checkpoint = CHECKPOINTS_DIR / f"modelA_seed_{seed}.keras"
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1,
            )
        ]
        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_validation, y_validation),
            epochs=20,
            batch_size=128,
            callbacks=callbacks,
            verbose=1,
        )
        model.save(checkpoint)
        history_for_plot[seed] = history.history

        probabilities = model.predict(x_test, batch_size=128, verbose=0).ravel()
        predictions = (probabilities >= 0.5).astype(int)
        all_rows.append(metrics_row("Bi-LSTM Model A", seed, y_test, predictions))

        pd.DataFrame(
            {
                "y_true": y_test,
                "y_probability": probabilities,
                "y_pred": predictions,
            }
        ).to_csv(
            METRICS_DIR / f"modelA_seed_{seed}_predictions.csv",
            index=False,
        )
        save_confusion_matrix(
            y_test,
            predictions,
            FIGURES_DIR / f"modelA_seed_{seed}_confusion_matrix.png",
            f"Model A Seed {seed}",
        )

    results = pd.DataFrame(all_rows)
    results.to_csv(METRICS_DIR / "modelA_results.csv", index=False)
    summary = results.drop(columns=["model", "seed"]).agg(["mean", "std"]).T
    summary["mean_plus_std"] = summary["mean"] + summary["std"]
    summary.to_csv(METRICS_DIR / "modelA_summary.csv")

    plt.figure(figsize=(10, 4))
    for seed, history in history_for_plot.items():
        plt.plot(history["accuracy"], label=f"Train seed {seed}")
        plt.plot(history["val_accuracy"], linestyle="--", label=f"Validation seed {seed}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model A Learning Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "modelA_curves.png", dpi=180)
    plt.close()

    print(results.to_string(index=False))
    print("\nMean and standard deviation:")
    print(summary[["mean", "std"]].to_string())


def main():
    train, validation, test = prepare_data()
    run_baselines(train, validation, test)
    run_model_a(train, validation, test)


if __name__ == "__main__":
    main()

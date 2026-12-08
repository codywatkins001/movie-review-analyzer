# AI Movie Review Analyzer
# Written by: Cody Watkins
# CS 212 Term Project
# Description: Trains a movie review sentiment classifier.

import os
import joblib
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline


CRITICS = [
    "Dennis+Schwartz",
    "James+Berardinelli",
    "Scott+Renshaw",
    "Steve+Rhodes"
]


def read_lines(path):
    lines = []

    with open(path, encoding="latin-1") as file:
        for line in file:
            lines.append(line.strip())

    return lines


def load_reviews(folder):
    texts = []
    labels = []

    sentiments = {
        0: "negative",
        1: "neutral",
        2: "positive"
    }

    for critic in CRITICS:
        text_lines = read_lines(
            os.path.join(folder, critic, "subj." + critic)
        )

        label_lines = read_lines(
            os.path.join(folder, critic, "label.3class." + critic)
        )

        for i in range(len(text_lines)):
            texts.append(text_lines[i])
            labels.append(sentiments[int(label_lines[i])])

    return texts, labels


def train_model():

    texts, labels = load_reviews("scaledata")

    print("\nTotal reviews:", len(texts))
    print("Negative:", labels.count("negative"))
    print("Neutral:", labels.count("neutral"))
    print("Positive:", labels.count("positive"))

    # Split the reviews into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    print("\nTraining reviews:", len(X_train))
    print("Testing reviews:", len(X_test))

    # Create the classification pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Parameters to test
    parameters = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2, 3],
        "clf__C": [0.1, 1, 10],
        "clf__class_weight": [None, "balanced"]
    }

    # Find the best model settings
    print("\nFinding the best model parameters...")

    grid_search = GridSearchCV(
        model,
        parameters,
        cv=5,
        n_jobs=-1,
        scoring="f1_macro",
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.2%}")

    # Use the best model found by grid search
    model = grid_search.best_estimator_

    print("\nModel trained successfully!")

    # Evaluate the model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.2%}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["negative", "neutral", "positive"]
    ))

    # Save the trained model
    joblib.dump(model, "sentiment_model.pkl")

    # Save the model statistics
    statistics = {
        "total_reviews": len(texts),
        "training_reviews": len(X_train),
        "testing_reviews": len(X_test),
        "accuracy": accuracy * 100,
        "cross_validation_score": grid_search.best_score_ * 100,
        "best_parameters": grid_search.best_params_
    }

    with open("model_stats.json", "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nModel saved successfully!")
    print("Model statistics saved successfully!")
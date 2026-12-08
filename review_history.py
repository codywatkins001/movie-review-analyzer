# Handles saving and displaying previous movie reviews.

import json
import os
from datetime import datetime


HISTORY_FILE = "review_history.json"


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_review(review, sentiment, confidence):
    history = load_history()

    entry = {
        "date": datetime.now().strftime("%m/%d/%Y %H:%M"),
        "review": review,
        "sentiment": sentiment,
        "confidence": round(confidence, 2)
    }

    history.append(entry)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nReview saved to history!")


def view_history():
    history = load_history()

    if not history:
        print("\nNo previous reviews found.")
        return

    print("\n--- Review History ---")

    for index, entry in enumerate(history, start=1):
        print(f"\nReview #{index}")
        print(f"Date: {entry['date']}")
        print(f"Review: {entry['review']}")
        print(f"Sentiment: {entry['sentiment'].capitalize()}")
        print(f"Confidence: {entry['confidence']:.2f}%")
        print("------------------------")


def clear_history():
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump([], file)

    print("\nReview history cleared.")
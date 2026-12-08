# Displays information about the trained AI model.

import json
import os


def view_model_stats():

    if not os.path.exists("model_stats.json"):
        print("\nNo model statistics found.")
        print("Please retrain the model.")
        return

    with open("model_stats.json", "r") as file:
        stats = json.load(file)

    print("\n--- AI Model Statistics ---")

    print(f"Total Reviews: {stats['total_reviews']:,}")
    print(f"Training Reviews: {stats['training_reviews']:,}")
    print(f"Testing Reviews: {stats['testing_reviews']:,}")

    print("\nClassifier: Logistic Regression")
    print(f"Testing Accuracy: {stats['accuracy']:.2f}%")
    print(f"Cross-Validation F1 Score: {stats['cross_validation_score']:.2f}%")

    print("\nBest Model Parameters:")

    for parameter, value in stats["best_parameters"].items():
        print(f"{parameter}: {value}")

    print("\nAI Analysis Methods:")
    print("VADER - Short reviews")
    print("Logistic Regression - Long reviews")

    print("---------------------------")
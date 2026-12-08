# AI Movie Review Analyzer
# Written by: Cody Watkins
# CS 212 Term Project
# Description: Allows users to analyze movie reviews using AI.

import joblib
import os

from train_model import train_model
from review_history import save_review, view_history, clear_history
from sentiment_analyzer import analyze_sentiment
from model_stats import view_model_stats


def analyze_review(model, review):

    prediction, probabilities, method = analyze_sentiment(
        model, review
    )

    score = float(probabilities[prediction]) * 100

    print("\n--- Analysis Results ---")
    print(f"Sentiment: {prediction.capitalize()}")
    print(f"Sentiment Score: {score:.2f}%")
    print(f"Analysis Method: {method}")

    print("\nSentiment Breakdown:")

    for sentiment, probability in probabilities.items():
        print(f"{sentiment.capitalize()}: {probability * 100:.2f}%")

    print("------------------------")

    save = input("\nSave this review? (y/n): ").strip().lower()

    if save == "y":
        save_review(review, prediction, score)


def main():

    if not os.path.exists("sentiment_model.pkl") or os.path.getsize("sentiment_model.pkl") == 0:
        print("Training AI model...")
        train_model()

    model = joblib.load("sentiment_model.pkl")

    print("\n==========================")
    print(" AI Movie Review Analyzer")
    print("==========================")

    while True:

        print("\n1. Analyze a movie review")
        print("2. View review history")
        print("3. Clear review history")
        print("4. View model statistics")
        print("5. Retrain AI model")
        print("6. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            review = input("\nEnter your movie review: ")

            if not review.strip():
                print("Please enter a valid review.")
                continue

            analyze_review(model, review)

        elif choice == "2":

            view_history()

        elif choice == "3":

            confirm = input("Clear all review history? (y/n): ")

            if confirm.strip().lower() == "y":
                clear_history()

        elif choice == "4":

            view_model_stats()

        elif choice == "5":

            confirm = input("Retrain the AI model? (y/n): ")

            if confirm.strip().lower() == "y":

                train_model()

                # Load the newly trained model
                model = joblib.load("sentiment_model.pkl")

                print("\nAI model updated successfully!")

        elif choice == "6":

            print("Thank you for using the Movie Review Analyzer!")
            break

        else:

            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
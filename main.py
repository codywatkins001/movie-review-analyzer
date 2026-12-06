import joblib
import os

from train_model import train_model


def analyze_review(model, review):
    prediction = model.predict([review])[0]
    probabilities = model.predict_proba([review])[0]

    confidence = max(probabilities) * 100

    print("\n--- Analysis Results ---")
    print(f"Sentiment: {prediction.capitalize()}")
    print(f"Confidence: {confidence:.2f}%")
    print("------------------------")


def main():
    # Train the model if it does not exist
    if not os.path.exists("sentiment_model.pkl"):
        print("Training AI model...")
        train_model()

    model = joblib.load("sentiment_model.pkl")

    print("\n==========================")
    print(" AI Movie Review Analyzer")
    print("==========================")

    while True:
        print("\n1. Analyze a movie review")
        print("2. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            review = input("\nEnter your movie review: ")

            if not review.strip():
                print("Please enter a valid review.")
                continue

            analyze_review(model, review)

        elif choice == "2":
            print("Thank you for using the Movie Review Analyzer!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
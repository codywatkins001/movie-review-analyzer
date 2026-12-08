# AI Movie Review Analyzer
# Written by: Cody Watkins
# CS 212 Term Project
# Description: Handles sentiment analysis using two AI techniques.

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(model, review):

    # Use VADER for short reviews
    if len(review.split()) <= 20:

        scores = analyzer.polarity_scores(review)

        probabilities = {
            "negative": scores["neg"],
            "neutral": scores["neu"],
            "positive": scores["pos"]
        }

        compound = scores["compound"]

        if compound >= 0.05:
            prediction = "positive"

        elif compound <= -0.05:
            prediction = "negative"

        else:
            prediction = "neutral"

        method = "VADER Sentiment Analysis"

    # Use Logistic Regression for longer reviews
    else:

        prediction = model.predict([review])[0]

        probabilities = dict(zip(
            model.classes_,
            model.predict_proba([review])[0]
        ))

        method = "Logistic Regression"

    return prediction, probabilities, method
# AI Movie Review Analyzer

**Developer:** Cody Watkins  
**Course:** CS 212 – Artificial Intelligence Programming  
**Project:** Term Project

## Project Description

For my term project, I created an AI movie review analyzer that allows users to enter movie reviews and find out if they are positive, negative, or neutral. The program also displays a sentiment breakdown and allows users to save their reviews and view them later.

I wanted to build on what I learned in Lab 3 while adding more functionality and another method of sentiment analysis.

## Features

- Analyze movie reviews.
- Classify reviews as positive, negative, or neutral.
- Display sentiment scores.
- Display which analysis method was used.
- Save and view previous reviews.
- Clear review history.
- View machine learning model statistics.
- Retrain the AI model from the main menu.

## How AI Is Used

My program uses two different methods of sentiment analysis. The first method uses Logistic Regression with TF-IDF to classify movie reviews. The second method uses VADER to analyze shorter reviews.

During testing, I noticed that my machine learning model struggled with short reviews, even when they contained clearly positive words. I decided to add VADER to help with this problem. Reviews containing 20 words or fewer use VADER, while longer reviews use Logistic Regression.

## Training Dataset

The dataset was reused from Lab 3 and contains 5,006 movie reviews from four different movie critics.

| Sentiment | Reviews |
|---|---:|
| Negative | 1,197 |
| Neutral | 1,915 |
| Positive | 1,894 |
| Total | 5,006 |

## Model Performance

I used GridSearchCV to find the best parameters for my Logistic Regression classifier.

- Training reviews: 3,754
- Testing reviews: 1,252
- Testing accuracy: 70.29%
- Cross-validation macro F1 score: 69.37%

These results represent the Logistic Regression model and not the entire hybrid sentiment analysis system.

## Technologies Used

- Python
- Scikit-learn
- Logistic Regression
- TF-IDF
- GridSearchCV
- VADER Sentiment Analysis
- Joblib
- JSON

## Installation

Install the project dependencies:

```powershell
uv sync
```

Run the application:

```powershell
uv run main.py
```

The program will train the model automatically if a saved model does not exist. The scaledata training dataset must be included in the project folder.

## Project Files

| File | Description |
|---|---|
| main.py | Main application and user menu |
| train_model.py | Trains and evaluates the machine learning model |
| sentiment_analyzer.py | Handles both sentiment analysis methods |
| review_history.py | Saves and displays previous reviews |
| model_stats.py | Displays model training statistics |

## Limitations

The AI is not always accurate because movie reviews can contain sarcasm, mixed opinions, and complicated language. The machine learning model also performs differently on short reviews compared to longer professional reviews.

## AI Usage

I used ChatGPT to help develop the application, troubleshoot errors, improve the sentiment analysis, and create documentation. I tested the application and made changes throughout development.

## Testing

I used Python's built-in unittest library to test the application.
The tests check sentiment classification, review history, model
statistics, menu options, and input validation.

To run the automated tests:

```powershell
uv run test_app.py
```
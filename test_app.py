# AI Movie Review Analyzer - CS 212 Term Project
# Tests sentiment analysis, review history, statistics, and the menu.

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import main
import review_history
from sentiment_analyzer import analyze_sentiment
from model_stats import view_model_stats


class TestSentimentAnalyzer(unittest.TestCase):
    def test_short_reviews(self):
        model = Mock()
        
    def test_word_limit(self):
        model = Mock()
        model.classes_ = ["negative", "neutral", "positive"]
        model.predict.return_value = ["positive"]
        model.predict_proba.return_value = [[0.1, 0.2, 0.7]]
        short_review = "movie " * 20
        long_review = "movie " * 21
        self.assertEqual(analyze_sentiment(model, short_review)[2],
                         "VADER Sentiment Analysis")
        prediction, scores, method = analyze_sentiment(model, long_review)
        self.assertEqual(method, "Logistic Regression")
        self.assertEqual(prediction, "positive")
        self.assertAlmostEqual(scores["positive"], 0.7)
        model.predict.assert_called_once_with([long_review])


class TestReviewHistory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "history.json"
        history_patch = patch.object(review_history, "HISTORY_FILE", str(self.path))
        history_patch.start()
        self.addCleanup(history_patch.stop)

    def test_empty_history(self):
        self.assertEqual(review_history.load_history(), [])
        with redirect_stdout(io.StringIO()) as output:
            review_history.view_history()
        self.assertIn("No previous reviews found", output.getvalue())

    def test_save_and_reload(self):
        with redirect_stdout(io.StringIO()):
            review_history.save_review("Great movie!", "positive", 80.126)
            review_history.save_review("Bad movie!", "negative", 90.0)
        history = review_history.load_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["review"], "Great movie!")
        self.assertEqual(history[0]["sentiment"], "positive")
        self.assertEqual(history[0]["confidence"], 80.13)
        self.assertTrue(history[0]["date"])
        with self.path.open(encoding="utf-8") as file:
            self.assertEqual(json.load(file), history)
        with redirect_stdout(io.StringIO()) as output:
            review_history.view_history()
        self.assertIn("Great movie!", output.getvalue())
        self.assertIn("Bad movie!", output.getvalue())

    def test_clear_history(self):
        with redirect_stdout(io.StringIO()):
            review_history.save_review("Great movie!", "positive", 80.0)
            review_history.clear_history()
        self.assertEqual(review_history.load_history(), [])


class TestModelStats(unittest.TestCase):
    def test_missing_stats(self):
        with patch("model_stats.os.path.exists", return_value=False):
            with redirect_stdout(io.StringIO()) as output:
                view_model_stats()
        self.assertIn("No model statistics found", output.getvalue())

    def test_display_stats(self):
        stats = {
            "total_reviews": 5006, "training_reviews": 3754,
            "testing_reviews": 1252, "accuracy": 70.29,
            "cross_validation_score": 69.37,
            "best_parameters": {"clf__C": 10},
        }
        with patch("model_stats.os.path.exists", return_value=True):
            with patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(stats))):
                with redirect_stdout(io.StringIO()) as output:
                    view_model_stats()
        self.assertIn("70.29%", output.getvalue())
        self.assertIn("69.37%", output.getvalue())
        self.assertIn("5,006", output.getvalue())


class TestMenu(unittest.TestCase):
    def test_invalid_and_empty_input(self):
        with patch("main.os.path.exists", return_value=True), \
             patch("main.os.path.getsize", return_value=100), \
             patch("main.joblib.load"), \
             patch("builtins.input", side_effect=["9", "1", "   ", "6"]):
            with redirect_stdout(io.StringIO()) as output:
                main.main()
        self.assertIn("Invalid choice", output.getvalue())
        self.assertIn("Please enter a valid review", output.getvalue())
        self.assertIn("Thank you", output.getvalue())

    def test_menu_options(self):
        with patch("main.os.path.exists", return_value=True), \
             patch("main.os.path.getsize", return_value=100), \
             patch("main.joblib.load") as load, \
             patch("main.view_history") as view, \
             patch("main.clear_history") as clear, \
             patch("main.view_model_stats") as stats, \
             patch("main.train_model") as train, \
             patch("builtins.input", side_effect=["2", "3", "n", "3", "y", "4", "5", "y", "6"]):
            with redirect_stdout(io.StringIO()):
                main.main()
        view.assert_called_once()
        clear.assert_called_once()
        stats.assert_called_once()
        train.assert_called_once()
        self.assertEqual(load.call_count, 2)

    def test_save_review_choice(self):
        model = Mock()
        with patch("main.save_review") as save, \
             patch("builtins.input", side_effect=["y", "n"]):
            with redirect_stdout(io.StringIO()):
                main.analyze_review(model, "This movie is amazing!")
                main.analyze_review(model, "This movie is amazing!")
        save.assert_called_once()
        self.assertEqual(save.call_args.args[:2], ("This movie is amazing!", "positive"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
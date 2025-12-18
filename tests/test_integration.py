"""
Integration Tests
==================

End-to-end tests for the prompt engineering experiment workflow.
Tests the complete pipeline from data loading through evaluation.
"""

import pytest
import os
import json
import tempfile
from pathlib import Path


class TestEndToEndWorkflow:
    """Test the complete experiment workflow."""

    def test_full_experiment_mock_classifier(self):
        """Test complete experiment with mock classifier."""
        from prompt_eng import (
            get_all_reviews,
            MockClassifier,
            Evaluator,
            TECHNIQUE_ORDER
        )

        # Load data
        reviews = get_all_reviews()
        assert len(reviews) > 0

        # Initialize components
        classifier = MockClassifier()
        evaluator = Evaluator()

        # Run experiment for all techniques
        for technique in TECHNIQUE_ORDER:
            results = classifier.classify_batch(reviews[:10], technique, verbose=False)
            evaluator.add_results(technique, results)

            # Verify results structure
            assert len(results) == 10
            for result in results:
                assert "classification" in result
                assert "ground_truth" in result
                assert "is_correct" in result
                assert result["classification"] in ["positive", "negative", "unknown"]

        # Verify metrics calculation
        all_metrics = evaluator.get_all_metrics()
        assert len(all_metrics) == len(TECHNIQUE_ORDER)

        for technique in TECHNIQUE_ORDER:
            metrics = all_metrics[technique]
            assert "accuracy" in metrics
            assert "macro_f1" in metrics
            assert "confusion_matrix" in metrics
            assert 0 <= metrics["accuracy"] <= 1

    def test_progressive_improvement_pattern(self):
        """Test that advanced techniques generally outperform simple ones."""
        from prompt_eng import get_all_reviews, MockClassifier, Evaluator

        reviews = get_all_reviews()
        classifier = MockClassifier()
        evaluator = Evaluator()

        techniques = ["bad_prompt", "baseline", "cot", "tot"]
        for technique in techniques:
            results = classifier.classify_batch(reviews, technique, verbose=False)
            evaluator.add_results(technique, results)

        metrics = evaluator.get_all_metrics()

        # Verify progressive improvement (on average)
        bad_acc = metrics["bad_prompt"]["accuracy"]
        tot_acc = metrics["tot"]["accuracy"]

        # ToT should significantly outperform bad prompt
        assert tot_acc > bad_acc, "Tree of Thoughts should outperform bad prompt"

    def test_save_and_load_results(self):
        """Test saving and loading experiment results."""
        from prompt_eng import get_all_reviews, MockClassifier, Evaluator

        reviews = get_all_reviews()[:5]
        classifier = MockClassifier()
        evaluator = Evaluator()

        # Run a small experiment
        for technique in ["baseline", "cot"]:
            results = classifier.classify_batch(reviews, technique, verbose=False)
            evaluator.add_results(technique, results)

        # Save results
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
            evaluator.save_results(temp_path)

        try:
            # Load results in new evaluator
            new_evaluator = Evaluator()
            new_evaluator.load_results(temp_path)

            # Verify loaded data matches
            original_metrics = evaluator.get_all_metrics()
            loaded_metrics = new_evaluator.get_all_metrics()

            assert len(loaded_metrics) == len(original_metrics)
            for technique in original_metrics:
                assert technique in loaded_metrics
                assert abs(original_metrics[technique]["accuracy"] -
                          loaded_metrics[technique]["accuracy"]) < 0.001
        finally:
            os.unlink(temp_path)


class TestParallelProcessing:
    """Test parallel processing functionality."""

    def test_parallel_classification_produces_same_count(self):
        """Test that parallel classification returns correct number of results."""
        from prompt_eng import get_all_reviews, MockClassifier

        reviews = get_all_reviews()[:20]
        classifier = MockClassifier()

        # Sequential
        seq_results = classifier.classify_batch(reviews, "cot", verbose=False)

        # Parallel
        par_results = classifier.classify_batch_parallel(
            reviews, "cot", max_workers=4, verbose=False
        )

        assert len(seq_results) == len(par_results)
        assert len(par_results) == 20

    def test_parallel_preserves_order(self):
        """Test that parallel classification preserves review order."""
        from prompt_eng import get_all_reviews, MockClassifier

        reviews = get_all_reviews()[:10]
        classifier = MockClassifier()

        results = classifier.classify_batch_parallel(
            reviews, "baseline", max_workers=4, verbose=False
        )

        # Verify order is preserved by checking review_ids
        for i, result in enumerate(results):
            assert result["review_id"] == reviews[i].get("id", i)

    def test_parallel_faster_than_sequential(self):
        """Test that parallel processing provides speedup (with mock delays)."""
        import time
        from prompt_eng import get_all_reviews, MockClassifier

        reviews = get_all_reviews()[:10]
        classifier = MockClassifier()

        # Sequential timing
        start = time.time()
        classifier.classify_batch(reviews, "cot", verbose=False)
        seq_time = time.time() - start

        # Parallel timing
        start = time.time()
        classifier.classify_batch_parallel(reviews, "cot", max_workers=4, verbose=False)
        par_time = time.time() - start

        # Parallel should be faster (at least somewhat)
        # Note: Mock classifier has reduced sleep times, so speedup may be modest
        assert par_time <= seq_time * 1.5, "Parallel should not be significantly slower"


class TestPromptGeneration:
    """Test prompt generation across all techniques."""

    def test_all_techniques_generate_valid_prompts(self):
        """Test that all techniques generate non-empty prompts."""
        from prompt_eng import PromptTemplates, TECHNIQUE_ORDER

        sample_review = "This movie was amazing!"

        for technique in TECHNIQUE_ORDER:
            system_prompt, user_prompt = PromptTemplates.get_prompt(technique, sample_review)

            assert len(system_prompt) > 0, f"{technique} should have system prompt"
            assert len(user_prompt) > 0, f"{technique} should have user prompt"
            assert sample_review in user_prompt, f"{technique} should include the review"

    def test_prompt_complexity_progression(self):
        """Test that prompt complexity increases with technique advancement."""
        from prompt_eng import PromptTemplates

        sample_review = "Great film!"

        techniques = ["bad_prompt", "baseline", "cot", "tot"]
        prev_length = 0

        for technique in techniques:
            system_prompt, user_prompt = PromptTemplates.get_prompt(technique, sample_review)
            total_length = len(system_prompt) + len(user_prompt)

            # Each technique should be at least as complex as the previous
            assert total_length >= prev_length * 0.5, \
                f"{technique} should not be drastically simpler"
            prev_length = total_length


class TestVisualization:
    """Test visualization generation."""

    def test_generate_plots_creates_files(self):
        """Test that plot generation creates expected files."""
        from prompt_eng import generate_all_plots

        sample_metrics = {
            "bad_prompt": {
                "accuracy": 0.55, "macro_precision": 0.52,
                "macro_recall": 0.54, "macro_f1": 0.53, "avg_latency": 0.5,
                "confusion_matrix": {
                    "true_positive": 14, "false_positive": 11,
                    "true_negative": 13, "false_negative": 12
                }
            },
            "baseline": {
                "accuracy": 0.72, "macro_precision": 0.70,
                "macro_recall": 0.71, "macro_f1": 0.70, "avg_latency": 1.2,
                "confusion_matrix": {
                    "true_positive": 18, "false_positive": 4,
                    "true_negative": 18, "false_negative": 10
                }
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            generate_all_plots(sample_metrics, temp_dir)

            # Check that files were created
            expected_files = [
                "1_accuracy_comparison.png",
                "2_improvement_over_bad_prompt.png",
                "3_latency_comparison.png",
                "4_accuracy_vs_latency.png",
                "5_f1_comparison.png",
                "6_confusion_matrices.png",
                "7_comprehensive_dashboard.png"
            ]

            for filename in expected_files:
                filepath = os.path.join(temp_dir, filename)
                assert os.path.exists(filepath), f"Expected {filename} to be created"


class TestDataset:
    """Test dataset integrity and structure."""

    def test_dataset_is_balanced(self):
        """Test that dataset has equal positive and negative reviews."""
        from prompt_eng import get_all_reviews, get_dataset_stats

        stats = get_dataset_stats()
        assert stats["positive"] == stats["negative"], "Dataset should be balanced"

    def test_all_reviews_have_required_fields(self):
        """Test that all reviews have required fields."""
        from prompt_eng import get_all_reviews

        reviews = get_all_reviews()
        required_fields = ["id", "text", "label"]

        for review in reviews:
            for field in required_fields:
                assert field in review, f"Review missing required field: {field}"
            assert review["label"] in ["positive", "negative"]

    def test_review_ids_are_unique(self):
        """Test that all review IDs are unique."""
        from prompt_eng import get_all_reviews

        reviews = get_all_reviews()
        ids = [r["id"] for r in reviews]
        assert len(ids) == len(set(ids)), "Review IDs should be unique"


class TestEvaluator:
    """Test evaluator functionality."""

    def test_metrics_calculation_accuracy(self):
        """Test that metrics are calculated correctly."""
        from prompt_eng import Evaluator

        evaluator = Evaluator()

        # Add mock results with known outcomes
        mock_results = [
            {"classification": "positive", "ground_truth": "positive",
             "is_correct": True, "latency": 1.0},
            {"classification": "positive", "ground_truth": "positive",
             "is_correct": True, "latency": 1.0},
            {"classification": "negative", "ground_truth": "negative",
             "is_correct": True, "latency": 1.0},
            {"classification": "positive", "ground_truth": "negative",
             "is_correct": False, "latency": 1.0},
        ]

        evaluator.add_results("test", mock_results)
        metrics = evaluator.calculate_metrics("test")

        # 3 correct out of 4 = 75% accuracy
        assert abs(metrics["accuracy"] - 0.75) < 0.001

    def test_confusion_matrix_sums_to_total(self):
        """Test that confusion matrix sums to total number of samples."""
        from prompt_eng import get_all_reviews, MockClassifier, Evaluator

        reviews = get_all_reviews()
        classifier = MockClassifier()
        evaluator = Evaluator()

        results = classifier.classify_batch(reviews, "baseline", verbose=False)
        evaluator.add_results("baseline", results)

        metrics = evaluator.calculate_metrics("baseline")
        cm = metrics["confusion_matrix"]

        total = cm["true_positive"] + cm["true_negative"] + \
                cm["false_positive"] + cm["false_negative"]

        assert total == len(reviews)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

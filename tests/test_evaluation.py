"""
Unit tests for evaluation module.
"""

import pytest
import sys
import os
import tempfile
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from prompt_eng.evaluation import (
    Evaluator,
    calculate_accuracy,
    calculate_confusion_matrix
)


class TestEvaluator:
    """Tests for the Evaluator class."""
    
    @pytest.fixture
    def evaluator(self):
        """Create evaluator instance."""
        return Evaluator()
    
    @pytest.fixture
    def sample_results(self):
        """Sample classification results."""
        return {
            "baseline": [
                {"is_correct": True, "classification": "positive", "ground_truth": "positive", 
                 "latency": 1.0, "difficulty": "easy", "prompt_tokens_estimate": 50, 
                 "response_tokens_estimate": 10},
                {"is_correct": False, "classification": "positive", "ground_truth": "negative", 
                 "latency": 1.1, "difficulty": "easy", "prompt_tokens_estimate": 50, 
                 "response_tokens_estimate": 10},
                {"is_correct": True, "classification": "negative", "ground_truth": "negative", 
                 "latency": 0.9, "difficulty": "medium", "prompt_tokens_estimate": 50, 
                 "response_tokens_estimate": 10},
                {"is_correct": True, "classification": "positive", "ground_truth": "positive", 
                 "latency": 1.0, "difficulty": "hard", "prompt_tokens_estimate": 50, 
                 "response_tokens_estimate": 10},
            ],
            "cot": [
                {"is_correct": True, "classification": "positive", "ground_truth": "positive", 
                 "latency": 2.5, "difficulty": "easy", "prompt_tokens_estimate": 150, 
                 "response_tokens_estimate": 100},
                {"is_correct": True, "classification": "negative", "ground_truth": "negative", 
                 "latency": 2.3, "difficulty": "easy", "prompt_tokens_estimate": 150, 
                 "response_tokens_estimate": 100},
                {"is_correct": True, "classification": "negative", "ground_truth": "negative", 
                 "latency": 2.7, "difficulty": "medium", "prompt_tokens_estimate": 150, 
                 "response_tokens_estimate": 100},
                {"is_correct": True, "classification": "positive", "ground_truth": "positive", 
                 "latency": 2.4, "difficulty": "hard", "prompt_tokens_estimate": 150, 
                 "response_tokens_estimate": 100},
            ]
        }
    
    def test_add_results(self, evaluator, sample_results):
        """Test adding results to evaluator."""
        evaluator.add_results("baseline", sample_results["baseline"])
        assert "baseline" in evaluator.results_by_technique
        assert len(evaluator.results_by_technique["baseline"]) == 4
        
    def test_calculate_metrics_accuracy(self, evaluator, sample_results):
        """Test accuracy calculation."""
        evaluator.add_results("baseline", sample_results["baseline"])
        metrics = evaluator.calculate_metrics("baseline")
        
        # 3 correct out of 4
        assert metrics["accuracy"] == 0.75
        assert metrics["correct"] == 3
        assert metrics["total_samples"] == 4
        
    def test_calculate_metrics_cot_perfect(self, evaluator, sample_results):
        """Test metrics for perfect classification."""
        evaluator.add_results("cot", sample_results["cot"])
        metrics = evaluator.calculate_metrics("cot")
        
        assert metrics["accuracy"] == 1.0
        assert metrics["correct"] == 4
        
    def test_calculate_metrics_confusion_matrix(self, evaluator, sample_results):
        """Test confusion matrix calculation."""
        evaluator.add_results("baseline", sample_results["baseline"])
        metrics = evaluator.calculate_metrics("baseline")
        
        cm = metrics["confusion_matrix"]
        assert "true_positive" in cm
        assert "false_positive" in cm
        assert "true_negative" in cm
        assert "false_negative" in cm
        
        # Verify counts
        assert cm["true_positive"] == 2  # correctly predicted positive
        assert cm["false_positive"] == 1  # incorrectly predicted positive
        assert cm["true_negative"] == 1  # correctly predicted negative
        assert cm["false_negative"] == 0  # incorrectly predicted negative
        
    def test_calculate_metrics_latency(self, evaluator, sample_results):
        """Test latency calculation."""
        evaluator.add_results("baseline", sample_results["baseline"])
        metrics = evaluator.calculate_metrics("baseline")
        
        assert metrics["avg_latency"] == pytest.approx(1.0, 0.1)
        assert metrics["total_latency"] == pytest.approx(4.0, 0.1)
        
    def test_calculate_metrics_no_results(self, evaluator):
        """Test metrics for non-existent technique."""
        metrics = evaluator.calculate_metrics("nonexistent")
        assert "error" in metrics
        
    def test_get_all_metrics(self, evaluator, sample_results):
        """Test getting all metrics."""
        evaluator.add_results("baseline", sample_results["baseline"])
        evaluator.add_results("cot", sample_results["cot"])
        
        all_metrics = evaluator.get_all_metrics()
        
        assert "baseline" in all_metrics
        assert "cot" in all_metrics
        
    def test_compare_techniques(self, evaluator, sample_results):
        """Test technique comparison."""
        evaluator.add_results("baseline", sample_results["baseline"])
        evaluator.add_results("cot", sample_results["cot"])
        
        comparison = evaluator.compare_techniques()
        
        assert "ranking_by_accuracy" in comparison
        assert "best_accuracy" in comparison
        assert comparison["best_accuracy"] == "cot"  # 100% accuracy
        
    def test_get_error_analysis(self, evaluator, sample_results):
        """Test error analysis."""
        # Add review text for error analysis
        results_with_text = sample_results["baseline"].copy()
        results_with_text[1]["review"] = "This is a bad movie"
        results_with_text[1]["review_id"] = 2
        
        evaluator.add_results("baseline", results_with_text)
        errors = evaluator.get_error_analysis("baseline")
        
        assert len(errors) == 1  # One error
        assert errors[0]["predicted"] == "positive"
        assert errors[0]["actual"] == "negative"
        
    def test_save_and_load_results(self, evaluator, sample_results):
        """Test saving and loading results."""
        evaluator.add_results("baseline", sample_results["baseline"])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            filepath = f.name
            
        try:
            evaluator.save_results(filepath)
            
            # Load in new evaluator
            new_evaluator = Evaluator()
            new_evaluator.load_results(filepath)
            
            assert "baseline" in new_evaluator.results_by_technique
        finally:
            os.unlink(filepath)


class TestCalculateAccuracy:
    """Tests for calculate_accuracy function."""
    
    def test_perfect_accuracy(self):
        """Test perfect accuracy calculation."""
        results = [
            {"is_correct": True},
            {"is_correct": True},
            {"is_correct": True},
        ]
        assert calculate_accuracy(results) == 1.0
        
    def test_zero_accuracy(self):
        """Test zero accuracy calculation."""
        results = [
            {"is_correct": False},
            {"is_correct": False},
            {"is_correct": False},
        ]
        assert calculate_accuracy(results) == 0.0
        
    def test_partial_accuracy(self):
        """Test partial accuracy calculation."""
        results = [
            {"is_correct": True},
            {"is_correct": False},
            {"is_correct": True},
            {"is_correct": False},
        ]
        assert calculate_accuracy(results) == 0.5
        
    def test_empty_results(self):
        """Test empty results."""
        assert calculate_accuracy([]) == 0.0


class TestCalculateConfusionMatrix:
    """Tests for calculate_confusion_matrix function."""
    
    def test_all_true_positives(self):
        """Test all true positives."""
        results = [
            {"classification": "positive", "ground_truth": "positive"},
            {"classification": "positive", "ground_truth": "positive"},
        ]
        cm = calculate_confusion_matrix(results)
        assert cm["TP"] == 2
        assert cm["FP"] == 0
        assert cm["TN"] == 0
        assert cm["FN"] == 0
        
    def test_mixed_results(self):
        """Test mixed classification results."""
        results = [
            {"classification": "positive", "ground_truth": "positive"},  # TP
            {"classification": "positive", "ground_truth": "negative"},  # FP
            {"classification": "negative", "ground_truth": "negative"},  # TN
            {"classification": "negative", "ground_truth": "positive"},  # FN
        ]
        cm = calculate_confusion_matrix(results)
        assert cm["TP"] == 1
        assert cm["FP"] == 1
        assert cm["TN"] == 1
        assert cm["FN"] == 1
        
    def test_empty_results(self):
        """Test empty results."""
        cm = calculate_confusion_matrix([])
        assert cm["TP"] == 0
        assert cm["FP"] == 0
        assert cm["TN"] == 0
        assert cm["FN"] == 0


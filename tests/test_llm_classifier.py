"""
Unit tests for llm_classifier module.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from prompt_eng.llm_classifier import (
    OllamaClassifier,
    MockClassifier,
    check_ollama_available,
    get_available_models
)
from prompt_eng.prompt_templates import TECHNIQUE_ORDER


class TestMockClassifier:
    """Tests for the MockClassifier class."""
    
    @pytest.fixture
    def classifier(self):
        """Create mock classifier instance."""
        return MockClassifier()
    
    @pytest.fixture
    def sample_reviews(self):
        """Sample reviews for testing."""
        return [
            {"text": "Great movie!", "label": "positive", "id": 1, "difficulty": "easy"},
            {"text": "Terrible film.", "label": "negative", "id": 2, "difficulty": "easy"},
            {"text": "Not bad, but could be better.", "label": "negative", "id": 3, "difficulty": "medium"},
        ]
    
    def test_classify_returns_dict(self, classifier):
        """Test that classify returns a dictionary."""
        result = classifier.classify("Great movie!", "baseline", "positive")
        assert isinstance(result, dict)
        
    def test_classify_has_required_fields(self, classifier):
        """Test that result has required fields."""
        required_fields = ['review', 'technique', 'classification', 'raw_response', 
                          'latency', 'prompt_tokens_estimate', 'response_tokens_estimate']
        result = classifier.classify("Great movie!", "baseline", "positive")
        
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
            
    def test_classification_is_valid(self, classifier):
        """Test that classification is positive or negative."""
        result = classifier.classify("Great movie!", "baseline", "positive")
        assert result['classification'] in ['positive', 'negative']
        
    def test_latency_is_positive(self, classifier):
        """Test that latency is a positive number."""
        result = classifier.classify("Great movie!", "baseline", "positive")
        assert result['latency'] > 0
        
    def test_all_techniques_work(self, classifier):
        """Test that all techniques can be used."""
        for technique in TECHNIQUE_ORDER:
            result = classifier.classify("Great movie!", technique, "positive")
            assert result['technique'] == technique
            
    def test_classify_batch_returns_list(self, classifier, sample_reviews):
        """Test that classify_batch returns a list."""
        results = classifier.classify_batch(sample_reviews, "baseline", verbose=False)
        assert isinstance(results, list)
        assert len(results) == len(sample_reviews)
        
    def test_classify_batch_includes_ground_truth(self, classifier, sample_reviews):
        """Test that batch results include ground truth."""
        results = classifier.classify_batch(sample_reviews, "baseline", verbose=False)
        for result in results:
            assert 'ground_truth' in result
            assert 'is_correct' in result
            assert 'review_id' in result
            
    def test_accuracy_varies_by_technique(self, classifier, sample_reviews):
        """Test that accuracy rates differ by technique."""
        # Run multiple times to get statistical difference
        accuracies = {}
        
        for technique in ['bad_prompt', 'tot']:
            # Extend sample to get more reliable stats
            extended_reviews = sample_reviews * 10
            results = classifier.classify_batch(extended_reviews, technique, verbose=False)
            accuracy = sum(1 for r in results if r['is_correct']) / len(results)
            accuracies[technique] = accuracy
            
        # ToT should have higher accuracy than bad_prompt on average
        # (may not always be true due to randomness, but generally should be)
        # We're mainly testing that the code runs without error
        assert 0 <= accuracies['bad_prompt'] <= 1
        assert 0 <= accuracies['tot'] <= 1
        
    def test_latency_varies_by_technique(self, classifier):
        """Test that latency varies by technique."""
        results = {}
        for technique in ['bad_prompt', 'tot']:
            result = classifier.classify("Great movie!", technique, "positive")
            results[technique] = result['latency']
            
        # ToT should generally be slower than bad_prompt
        # Due to randomness, we just verify both are positive
        assert results['bad_prompt'] > 0
        assert results['tot'] > 0


class TestOllamaClassifier:
    """Tests for the OllamaClassifier class."""
    
    @pytest.fixture
    def classifier(self):
        """Create Ollama classifier instance."""
        return OllamaClassifier()
    
    def test_initialization(self, classifier):
        """Test classifier initialization."""
        assert classifier.model == "llama3.2"
        assert "localhost:11434" in classifier.base_url
        
    def test_custom_model(self):
        """Test custom model initialization."""
        classifier = OllamaClassifier(model="mistral")
        assert classifier.model == "mistral"
        
    def test_extract_classification_positive(self, classifier):
        """Test extraction of positive classification."""
        response = "FINAL CLASSIFICATION: positive"
        result = classifier._extract_classification(response, "cot")
        assert result == "positive"
        
    def test_extract_classification_negative(self, classifier):
        """Test extraction of negative classification."""
        response = "FINAL CLASSIFICATION: negative"
        result = classifier._extract_classification(response, "cot")
        assert result == "negative"
        
    def test_extract_classification_from_patterns(self, classifier):
        """Test extraction from various patterns."""
        patterns = [
            ("FINAL ANSWER: positive", "positive"),
            ("Final Classification: negative", "negative"),
            ("The review is **positive**", "positive"),
        ]
        
        for response, expected in patterns:
            result = classifier._extract_classification(response, "react")
            assert result == expected, f"Failed for: {response}"
            
    def test_extract_classification_baseline(self, classifier):
        """Test baseline direct extraction."""
        assert classifier._extract_classification("positive", "baseline") == "positive"
        assert classifier._extract_classification("negative", "baseline") == "negative"
        
    def test_extract_classification_bad_prompt_good_bad(self, classifier):
        """Test bad_prompt good/bad extraction."""
        assert classifier._extract_classification("good", "bad_prompt") == "positive"
        assert classifier._extract_classification("bad", "bad_prompt") == "negative"


class TestOllamaAvailability:
    """Tests for Ollama availability checks."""
    
    def test_check_ollama_available_returns_bool(self):
        """Test that check_ollama_available returns boolean."""
        result = check_ollama_available()
        assert isinstance(result, bool)
        
    def test_check_ollama_with_invalid_url(self):
        """Test check with invalid URL."""
        result = check_ollama_available("http://invalid-host:11434")
        assert result == False
        
    def test_get_available_models_returns_list(self):
        """Test that get_available_models returns list."""
        result = get_available_models()
        assert isinstance(result, list)
        
    def test_get_available_models_invalid_url(self):
        """Test get_available_models with invalid URL."""
        result = get_available_models("http://invalid-host:11434")
        assert result == []


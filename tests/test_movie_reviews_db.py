"""
Unit tests for movie_reviews_db module.
"""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from prompt_eng.movie_reviews_db import (
    MOVIE_REVIEWS,
    get_all_reviews,
    get_reviews_by_label,
    get_reviews_by_difficulty,
    get_review_by_id,
    get_dataset_stats
)


class TestMovieReviewsDB:
    """Tests for the movie reviews database."""
    
    def test_movie_reviews_not_empty(self):
        """Test that database is not empty."""
        assert len(MOVIE_REVIEWS) > 0
        
    def test_movie_reviews_has_expected_count(self):
        """Test that database has expected number of reviews."""
        assert len(MOVIE_REVIEWS) == 50
        
    def test_review_structure(self):
        """Test that each review has required fields."""
        required_fields = ['text', 'label', 'id']
        for review in MOVIE_REVIEWS:
            for field in required_fields:
                assert field in review, f"Review missing field: {field}"
                
    def test_review_labels_valid(self):
        """Test that all labels are valid (positive/negative)."""
        valid_labels = ['positive', 'negative']
        for review in MOVIE_REVIEWS:
            assert review['label'] in valid_labels, f"Invalid label: {review['label']}"
            
    def test_review_ids_unique(self):
        """Test that all review IDs are unique."""
        ids = [r['id'] for r in MOVIE_REVIEWS]
        assert len(ids) == len(set(ids)), "Duplicate IDs found"
        
    def test_get_all_reviews(self):
        """Test get_all_reviews returns all reviews."""
        reviews = get_all_reviews()
        assert len(reviews) == len(MOVIE_REVIEWS)
        # Verify it returns a list
        assert isinstance(reviews, list)
        
    def test_get_reviews_by_label_positive(self):
        """Test filtering by positive label."""
        positive = get_reviews_by_label('positive')
        assert len(positive) == 25
        assert all(r['label'] == 'positive' for r in positive)
        
    def test_get_reviews_by_label_negative(self):
        """Test filtering by negative label."""
        negative = get_reviews_by_label('negative')
        assert len(negative) == 25
        assert all(r['label'] == 'negative' for r in negative)
        
    def test_get_reviews_by_label_invalid(self):
        """Test filtering by invalid label returns empty."""
        invalid = get_reviews_by_label('neutral')
        assert len(invalid) == 0
        
    def test_get_reviews_by_difficulty(self):
        """Test filtering by difficulty level."""
        easy = get_reviews_by_difficulty('easy')
        medium = get_reviews_by_difficulty('medium')
        hard = get_reviews_by_difficulty('hard')
        
        assert len(easy) > 0
        assert len(medium) > 0
        assert len(hard) > 0
        assert len(easy) + len(medium) + len(hard) == 50
        
    def test_get_review_by_id_exists(self):
        """Test getting review by valid ID."""
        review = get_review_by_id(1)
        assert review is not None
        assert review['id'] == 1
        
    def test_get_review_by_id_not_exists(self):
        """Test getting review by invalid ID."""
        review = get_review_by_id(999)
        assert review is None
        
    def test_get_dataset_stats(self):
        """Test dataset statistics."""
        stats = get_dataset_stats()
        
        assert stats['total'] == 50
        assert stats['positive'] == 25
        assert stats['negative'] == 25
        assert stats['balance'] == '25/25'
        assert 'by_difficulty' in stats
        
    def test_balanced_dataset(self):
        """Test that dataset is balanced."""
        positive = len(get_reviews_by_label('positive'))
        negative = len(get_reviews_by_label('negative'))
        assert positive == negative, "Dataset is not balanced"


class TestReviewContent:
    """Tests for review content quality."""
    
    def test_reviews_not_empty_strings(self):
        """Test that review texts are not empty."""
        for review in MOVIE_REVIEWS:
            assert len(review['text'].strip()) > 0
            
    def test_reviews_reasonable_length(self):
        """Test that reviews are reasonable length."""
        for review in MOVIE_REVIEWS:
            text_len = len(review['text'])
            assert 10 < text_len < 200, f"Review length unusual: {text_len}"
            
    def test_positive_reviews_contain_positive_words(self):
        """Test that positive reviews generally contain positive indicators."""
        positive_words = ['good', 'great', 'amazing', 'excellent', 'love', 
                         'best', 'brilliant', 'masterpiece', 'fantastic',
                         'wonderful', 'enjoy', 'beautiful', 'perfect', 
                         'incredible', 'outstanding', 'heartwarming', 'touching',
                         'thrilling', 'hilarious', 'stunning', 'inspired',
                         'favorite', 'satisfying', 'charming', 'delivers']
        
        positive_reviews = get_reviews_by_label('positive')
        reviews_with_positive_words = 0
        
        for review in positive_reviews:
            text_lower = review['text'].lower()
            if any(word in text_lower for word in positive_words):
                reviews_with_positive_words += 1
                
        # At least 40% should have obvious positive words (some are tricky)
        assert reviews_with_positive_words >= len(positive_reviews) * 0.4


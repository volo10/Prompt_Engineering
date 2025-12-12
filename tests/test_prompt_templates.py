"""
Unit tests for prompt_templates module.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from prompt_eng.prompt_templates import (
    PromptTemplates,
    TECHNIQUE_INFO,
    TECHNIQUE_ORDER,
    PROMPT_PROGRESSION
)


class TestPromptTemplates:
    """Tests for the PromptTemplates class."""
    
    @pytest.fixture
    def sample_review(self):
        """Sample review for testing."""
        return "This movie was absolutely fantastic!"
    
    def test_all_techniques_available(self):
        """Test that all techniques are available."""
        expected_techniques = ['bad_prompt', 'baseline', 'reasoning', 'cot', 'react', 'tot']
        for technique in expected_techniques:
            assert technique in TECHNIQUE_ORDER
            
    def test_get_bad_prompt(self, sample_review):
        """Test bad prompt generation."""
        system, user = PromptTemplates.get_bad_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Bad prompt should be very short
        assert len(system) < 50
        
    def test_get_baseline_prompt(self, sample_review):
        """Test baseline prompt generation."""
        system, user = PromptTemplates.get_baseline_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Should have examples
        assert 'positive' in user.lower()
        assert 'negative' in user.lower()
        
    def test_get_reasoning_prompt(self, sample_review):
        """Test reasoning prompt generation."""
        system, user = PromptTemplates.get_reasoning_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Should ask for reasoning
        assert 'reasoning' in user.lower() or 'reason' in system.lower()
        
    def test_get_cot_prompt(self, sample_review):
        """Test Chain of Thought prompt generation."""
        system, user = PromptTemplates.get_cot_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Should have step-by-step instructions
        assert 'step' in user.lower()
        
    def test_get_react_prompt(self, sample_review):
        """Test ReAct prompt generation."""
        system, user = PromptTemplates.get_react_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Should mention tools
        assert 'action' in user.lower()
        assert 'thought' in user.lower()
        
    def test_get_tot_prompt(self, sample_review):
        """Test Tree of Thoughts prompt generation."""
        system, user = PromptTemplates.get_tot_prompt(sample_review)
        
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert sample_review in user
        # Should mention multiple paths
        assert 'path' in user.lower()
        
    def test_get_prompt_dispatches_correctly(self, sample_review):
        """Test that get_prompt dispatches to correct method."""
        for technique in TECHNIQUE_ORDER:
            system, user = PromptTemplates.get_prompt(technique, sample_review)
            assert isinstance(system, str)
            assert isinstance(user, str)
            assert len(system) > 0
            assert len(user) > 0
            
    def test_get_prompt_invalid_technique(self, sample_review):
        """Test that invalid technique raises error."""
        with pytest.raises(ValueError):
            PromptTemplates.get_prompt('invalid_technique', sample_review)
            
    def test_prompt_contains_review(self, sample_review):
        """Test that all prompts contain the review text."""
        for technique in TECHNIQUE_ORDER:
            system, user = PromptTemplates.get_prompt(technique, sample_review)
            assert sample_review in user
            
    def test_prompts_increase_in_complexity(self, sample_review):
        """Test that prompts generally increase in length with complexity."""
        lengths = []
        for technique in TECHNIQUE_ORDER:
            system, user = PromptTemplates.get_prompt(technique, sample_review)
            total_length = len(system) + len(user)
            lengths.append(total_length)
        
        # Bad prompt should be shortest
        assert lengths[0] < lengths[1]
        # Most advanced should be longer than baseline
        assert lengths[-1] > lengths[1]


class TestTechniqueInfo:
    """Tests for technique information dictionaries."""
    
    def test_all_techniques_have_info(self):
        """Test that all techniques have info entries."""
        for technique in TECHNIQUE_ORDER:
            assert technique in TECHNIQUE_INFO
            
    def test_info_has_required_fields(self):
        """Test that each info entry has required fields."""
        required_fields = ['name', 'description', 'complexity', 'expected_tokens']
        for technique, info in TECHNIQUE_INFO.items():
            for field in required_fields:
                assert field in info, f"{technique} missing {field}"
                
    def test_complexity_values_valid(self):
        """Test that complexity values are valid integers."""
        for technique, info in TECHNIQUE_INFO.items():
            assert isinstance(info['complexity'], int)
            assert 0 <= info['complexity'] <= 5
            
    def test_complexity_increases_in_order(self):
        """Test that complexity increases with technique order."""
        complexities = [TECHNIQUE_INFO[t]['complexity'] for t in TECHNIQUE_ORDER]
        for i in range(len(complexities) - 1):
            assert complexities[i] <= complexities[i+1], \
                f"Complexity should increase: {TECHNIQUE_ORDER[i]} -> {TECHNIQUE_ORDER[i+1]}"


class TestPromptProgression:
    """Tests for prompt progression documentation."""
    
    def test_progression_exists(self):
        """Test that progression documentation exists."""
        assert len(PROMPT_PROGRESSION) > 0
        
    def test_progression_has_title(self):
        """Test that each progression has a title."""
        for key, progression in PROMPT_PROGRESSION.items():
            assert 'title' in progression


class TestSpecialCharacterHandling:
    """Tests for special character handling in prompts."""
    
    def test_review_with_quotes(self):
        """Test handling review with quotes."""
        review = 'This movie was "amazing" and \'brilliant\'!'
        system, user = PromptTemplates.get_prompt('baseline', review)
        assert review in user
        
    def test_review_with_newlines(self):
        """Test handling review with newlines."""
        review = "Great movie.\nWould watch again."
        system, user = PromptTemplates.get_prompt('baseline', review)
        assert review in user
        
    def test_review_with_unicode(self):
        """Test handling review with unicode."""
        review = "Amazing movie! 🎬 ⭐⭐⭐⭐⭐"
        system, user = PromptTemplates.get_prompt('baseline', review)
        assert review in user


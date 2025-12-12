"""
Prompt Engineering Experiment Package
=====================================

A comprehensive toolkit for comparing prompt engineering techniques
for LLM-based sentiment classification of movie reviews.

Techniques Implemented:
- bad_prompt: Poorly written baseline for comparison
- baseline: Simple few-shot prompting
- reasoning: Explicit reasoning request
- cot: Chain of Thought
- react: Reasoning + Acting
- tot: Tree of Thoughts

Usage:
    from prompt_eng import run_experiment, OllamaClassifier
    
    classifier = OllamaClassifier(model="llama3.2")
    results = classifier.classify("Great movie!", technique="cot")
"""

__version__ = "1.0.0"
__author__ = "Prompt Engineering Lab"

from .movie_reviews_db import (
    get_all_reviews,
    get_reviews_by_label,
    get_review_by_id,
    get_dataset_stats,
    MOVIE_REVIEWS
)

from .prompt_templates import (
    PromptTemplates,
    TECHNIQUE_INFO,
    TECHNIQUE_ORDER
)

from .llm_classifier import (
    OllamaClassifier,
    MockClassifier,
    check_ollama_available,
    get_available_models
)

from .evaluation import (
    Evaluator,
    calculate_accuracy,
    calculate_confusion_matrix
)

from .visualize_results import (
    generate_all_plots,
    create_comprehensive_dashboard
)

__all__ = [
    # Database
    "get_all_reviews",
    "get_reviews_by_label", 
    "get_review_by_id",
    "get_dataset_stats",
    "MOVIE_REVIEWS",
    # Prompts
    "PromptTemplates",
    "TECHNIQUE_INFO",
    "TECHNIQUE_ORDER",
    # Classifiers
    "OllamaClassifier",
    "MockClassifier",
    "check_ollama_available",
    "get_available_models",
    # Evaluation
    "Evaluator",
    "calculate_accuracy",
    "calculate_confusion_matrix",
    # Visualization
    "generate_all_plots",
    "create_comprehensive_dashboard",
]


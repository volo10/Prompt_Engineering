#!/usr/bin/env python3
"""
Prompt Engineering Experiment: Movie Review Sentiment Classification
====================================================================

This script runs a comprehensive comparison of different prompt engineering
techniques for classifying movie reviews as positive or negative.

Techniques compared (in order of sophistication):
1. Bad Prompt - Poorly written baseline (demonstrates what NOT to do)
2. Baseline (Few-Shot) - Simple, clear prompt with examples
3. Reasoning - Explicit reasoning request before classification
4. Chain of Thought (CoT) - Step-by-step reasoning before answer
5. ReAct - Reasoning + Acting with simulated tools
6. Tree of Thoughts (ToT) - Multiple interpretation paths

Usage:
    python -m prompt_eng                    # Run with Ollama (default)
    python -m prompt_eng --mock             # Run with mock classifier (for testing)
    python -m prompt_eng --model llama3.2   # Specify Ollama model
    python -m prompt_eng --subset 20        # Use subset of reviews
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from .movie_reviews_db import get_all_reviews, get_dataset_stats
from .prompt_templates import PromptTemplates, TECHNIQUE_INFO, TECHNIQUE_ORDER
from .llm_classifier import OllamaClassifier, MockClassifier, check_ollama_available
from .evaluation import Evaluator
from .visualize_results import generate_all_plots


def print_header():
    """Print experiment header."""
    print("\n" + "=" * 70)
    print("    PROMPT ENGINEERING EXPERIMENT")
    print("    Movie Review Sentiment Classification")
    print("=" * 70)
    print(f"    Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")


def print_dataset_info():
    """Print dataset information."""
    stats = get_dataset_stats()
    print("DATASET INFORMATION")
    print("-" * 40)
    print(f"   Total reviews: {stats['total']}")
    print(f"   Positive: {stats['positive']}")
    print(f"   Negative: {stats['negative']}")
    print(f"   Balance: {stats['balance']}")
    print(f"   By difficulty: {stats['by_difficulty']}")
    print()


def print_techniques_info():
    """Print information about techniques being tested."""
    print("TECHNIQUES BEING TESTED (ordered by sophistication)")
    print("-" * 50)
    for key in TECHNIQUE_ORDER:
        info = TECHNIQUE_INFO[key]
        complexity = info['complexity']
        stars = '*' * (complexity + 1) if complexity >= 0 else '-'
        print(f"\n   {info['name']}")
        print(f"   |-- {info['description']}")
        print(f"       Complexity: {stars}")
    print()


def run_experiment(classifier, reviews: list, techniques: list = None, 
                  verbose: bool = True) -> "Evaluator":
    """
    Run the classification experiment with all techniques.
    
    Args:
        classifier: The classifier instance (Ollama or Mock)
        reviews: List of review dictionaries
        techniques: List of techniques to test (default: all)
        verbose: Print progress information
        
    Returns:
        Evaluator instance with all results
    """
    if techniques is None:
        techniques = TECHNIQUE_ORDER
    
    evaluator = Evaluator()
    
    print("RUNNING EXPERIMENTS")
    print("-" * 40)
    
    for technique in techniques:
        info = TECHNIQUE_INFO.get(technique, {})
        print(f"\n> Testing {info.get('name', technique)}...")
        
        start_time = time.time()
        results = classifier.classify_batch(reviews, technique, verbose=verbose)
        total_time = time.time() - start_time
        
        evaluator.add_results(technique, results)
        
        # Quick stats
        accuracy = sum(1 for r in results if r['is_correct']) / len(results) * 100
        avg_latency = sum(r['latency'] for r in results) / len(results)
        
        print(f"   Completed in {total_time:.1f}s")
        print(f"   Accuracy: {accuracy:.1f}%")
        print(f"   Avg Latency: {avg_latency:.2f}s per review")
    
    return evaluator


def display_example_prompts(sample_review: str = None):
    """Display example prompts for each technique."""
    if sample_review is None:
        sample_review = "Despite some flaws, I found myself enjoying this movie."
    
    print("\nEXAMPLE PROMPTS")
    print("=" * 70)
    print(f"Sample review: \"{sample_review}\"")
    print("=" * 70)
    
    for technique in TECHNIQUE_ORDER:
        info = TECHNIQUE_INFO[technique]
        system_prompt, user_prompt = PromptTemplates.get_prompt(technique, sample_review)
        
        print(f"\n{'-' * 70}")
        print(f"TECHNIQUE: {info['name']}")
        print(f"{'-' * 70}")
        print("\n[SYSTEM PROMPT]")
        print(system_prompt[:300] + "..." if len(system_prompt) > 300 else system_prompt)
        print("\n[USER PROMPT - First 400 chars]")
        print(user_prompt[:400] + "..." if len(user_prompt) > 400 else user_prompt)


def display_error_analysis(evaluator: Evaluator, technique: str, limit: int = 5):
    """Display error analysis for a technique."""
    errors = evaluator.get_error_analysis(technique)
    
    if not errors:
        print(f"\n[OK] No errors for {technique.upper()}")
        return
    
    print(f"\n[ERRORS] {technique.upper()} ({len(errors)} errors)")
    print("-" * 60)
    
    for i, error in enumerate(errors[:limit]):
        print(f"\n{i+1}. Review: \"{error['review'][:80]}...\"")
        print(f"   Predicted: {error['predicted']} | Actual: {error['actual']} | Difficulty: {error['difficulty']}")


def save_results(evaluator: Evaluator, output_dir: str = "results"):
    """Save all results to files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_file = os.path.join(output_dir, f"experiment_results_{timestamp}.json")
    evaluator.save_results(metrics_file)
    
    # Generate plots
    metrics = evaluator.get_all_metrics()
    generate_all_plots(metrics, os.path.join(output_dir, "plots"))
    
    return metrics_file


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Prompt Engineering Experiment for Movie Review Classification"
    )
    parser.add_argument("--mock", action="store_true",
                       help="Use mock classifier instead of Ollama")
    parser.add_argument("--model", type=str, default="llama3.2",
                       help="Ollama model to use (default: llama3.2)")
    parser.add_argument("--subset", type=int, default=None,
                       help="Use a subset of reviews (for faster testing)")
    parser.add_argument("--output", type=str, default="results",
                       help="Output directory for results")
    parser.add_argument("--show-prompts", action="store_true",
                       help="Display example prompts and exit")
    parser.add_argument("--techniques", type=str, nargs="+",
                       default=TECHNIQUE_ORDER,
                       help="Techniques to test")
    parser.add_argument("--quiet", action="store_true",
                       help="Reduce output verbosity")
    
    args = parser.parse_args()
    
    # Print header
    print_header()
    
    # Show prompts only
    if args.show_prompts:
        display_example_prompts()
        return
    
    # Dataset info
    print_dataset_info()
    print_techniques_info()
    
    # Get reviews
    reviews = get_all_reviews()
    if args.subset:
        reviews = reviews[:args.subset]
        print(f"[NOTE] Using subset of {len(reviews)} reviews\n")
    
    # Initialize classifier
    use_mock = args.mock
    
    if not use_mock:
        print("Checking Ollama connection...")
        if check_ollama_available():
            print(f"   [OK] Ollama is available")
            print(f"   Using model: {args.model}\n")
            classifier = OllamaClassifier(model=args.model)
        else:
            print("   [X] Ollama is not available")
            print("   Falling back to mock classifier\n")
            use_mock = True
    
    if use_mock:
        print("[MOCK] Using Mock Classifier (simulated results)\n")
        classifier = MockClassifier()
    
    # Run experiments
    evaluator = run_experiment(
        classifier, 
        reviews, 
        techniques=args.techniques,
        verbose=not args.quiet
    )
    
    # Print summary table
    evaluator.print_summary_table()
    
    # Error analysis
    print("\nERROR ANALYSIS (First 3 errors per technique)")
    print("-" * 60)
    for technique in args.techniques:
        display_error_analysis(evaluator, technique, limit=3)
    
    # Save results
    print(f"\nSAVING RESULTS")
    print("-" * 40)
    metrics_file = save_results(evaluator, args.output)
    print(f"\n[OK] Results saved to: {args.output}/")
    print(f"  - Metrics: {metrics_file}")
    print(f"  - Plots: {args.output}/plots/")
    
    # Final summary
    comparison = evaluator.compare_techniques()
    best = comparison.get("best_accuracy")
    
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    
    if best:
        metrics = evaluator.get_all_metrics()
        best_acc = metrics.get(best, {}).get("accuracy", 0) * 100
        bad_acc = metrics.get("bad_prompt", {}).get("accuracy", 0) * 100
        improvement = best_acc - bad_acc
        
        print(f"\n   Best Performing Technique: {TECHNIQUE_INFO[best]['name']}")
        print(f"   Best Accuracy: {best_acc:.1f}%")
        print(f"   Improvement over Bad Prompt: {improvement:+.1f}%")
    
    print("\n   Key Findings:")
    for technique in args.techniques:
        if technique != "bad_prompt":
            imp = comparison.get("improvements_over_bad_prompt", {}).get(technique, {})
            acc_imp = imp.get("accuracy_improvement_pct", 0)
            print(f"   - {TECHNIQUE_INFO[technique]['name']}: {acc_imp:+.1f}% vs bad prompt")
    
    print("\n" + "=" * 70)
    print(f"   View plots in: {args.output}/plots/")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()


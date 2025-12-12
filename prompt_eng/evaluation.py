"""
Evaluation Module
=================

Calculates metrics and compares prompt engineering techniques.
Provides accuracy, precision, recall, F1, and latency analysis.
"""

import json
from typing import Dict, List, Optional
from collections import defaultdict
import numpy as np


class Evaluator:
    """Evaluates and compares classification results across techniques."""
    
    def __init__(self):
        self.results_by_technique = defaultdict(list)
        
    def add_results(self, technique: str, results: List[Dict]):
        """Add classification results for a technique."""
        self.results_by_technique[technique] = results
        
    def calculate_metrics(self, technique: str) -> Dict:
        """
        Calculate comprehensive metrics for a technique.
        
        Returns:
            Dictionary with accuracy, precision, recall, F1, latency metrics
        """
        results = self.results_by_technique.get(technique, [])
        if not results:
            return {"error": "No results found for this technique"}
        
        # Basic counts
        total = len(results)
        correct = sum(1 for r in results if r.get("is_correct", False))
        
        # Calculate by class
        tp_pos = sum(1 for r in results 
                    if r.get("classification") == "positive" and r.get("ground_truth") == "positive")
        fp_pos = sum(1 for r in results 
                    if r.get("classification") == "positive" and r.get("ground_truth") == "negative")
        fn_pos = sum(1 for r in results 
                    if r.get("classification") == "negative" and r.get("ground_truth") == "positive")
        tn_pos = sum(1 for r in results 
                    if r.get("classification") == "negative" and r.get("ground_truth") == "negative")
        
        # Accuracy
        accuracy = correct / total if total > 0 else 0
        
        # Precision, Recall, F1 for positive class
        precision_pos = tp_pos / (tp_pos + fp_pos) if (tp_pos + fp_pos) > 0 else 0
        recall_pos = tp_pos / (tp_pos + fn_pos) if (tp_pos + fn_pos) > 0 else 0
        f1_pos = 2 * (precision_pos * recall_pos) / (precision_pos + recall_pos) \
                 if (precision_pos + recall_pos) > 0 else 0
        
        # Precision, Recall, F1 for negative class
        precision_neg = tn_pos / (tn_pos + fn_pos) if (tn_pos + fn_pos) > 0 else 0
        recall_neg = tn_pos / (tn_pos + fp_pos) if (tn_pos + fp_pos) > 0 else 0
        f1_neg = 2 * (precision_neg * recall_neg) / (precision_neg + recall_neg) \
                 if (precision_neg + recall_neg) > 0 else 0
        
        # Macro averages
        macro_precision = (precision_pos + precision_neg) / 2
        macro_recall = (recall_pos + recall_neg) / 2
        macro_f1 = (f1_pos + f1_neg) / 2
        
        # Latency metrics
        latencies = [r.get("latency", 0) for r in results]
        avg_latency = np.mean(latencies) if latencies else 0
        total_latency = sum(latencies)
        
        # Token estimates
        prompt_tokens = sum(r.get("prompt_tokens_estimate", 0) for r in results)
        response_tokens = sum(r.get("response_tokens_estimate", 0) for r in results)
        
        # Unknown classifications
        unknown_count = sum(1 for r in results if r.get("classification") == "unknown")
        
        # Accuracy by difficulty
        accuracy_by_difficulty = {}
        for difficulty in ["easy", "medium", "hard"]:
            diff_results = [r for r in results if r.get("difficulty") == difficulty]
            if diff_results:
                diff_correct = sum(1 for r in diff_results if r.get("is_correct", False))
                accuracy_by_difficulty[difficulty] = diff_correct / len(diff_results)
        
        return {
            "technique": technique,
            "total_samples": total,
            "correct": correct,
            "accuracy": accuracy,
            "precision_positive": precision_pos,
            "recall_positive": recall_pos,
            "f1_positive": f1_pos,
            "precision_negative": precision_neg,
            "recall_negative": recall_neg,
            "f1_negative": f1_neg,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "avg_latency": avg_latency,
            "total_latency": total_latency,
            "total_prompt_tokens": prompt_tokens,
            "total_response_tokens": response_tokens,
            "unknown_classifications": unknown_count,
            "accuracy_by_difficulty": accuracy_by_difficulty,
            "confusion_matrix": {
                "true_positive": tp_pos,
                "false_positive": fp_pos,
                "true_negative": tn_pos,
                "false_negative": fn_pos
            }
        }
    
    def get_all_metrics(self) -> Dict[str, Dict]:
        """Calculate metrics for all techniques."""
        return {
            technique: self.calculate_metrics(technique)
            for technique in self.results_by_technique
        }
    
    def compare_techniques(self) -> Dict:
        """
        Compare all techniques and provide summary.
        
        Returns:
            Dictionary with comparison data and rankings
        """
        all_metrics = self.get_all_metrics()
        
        # Rankings
        by_accuracy = sorted(all_metrics.items(), 
                            key=lambda x: x[1].get("accuracy", 0), 
                            reverse=True)
        by_f1 = sorted(all_metrics.items(),
                      key=lambda x: x[1].get("macro_f1", 0),
                      reverse=True)
        by_latency = sorted(all_metrics.items(),
                           key=lambda x: x[1].get("avg_latency", float('inf')))
        
        # Improvement analysis (over bad_prompt as true baseline)
        bad_prompt_acc = all_metrics.get("bad_prompt", {}).get("accuracy", 0)
        baseline_acc = all_metrics.get("baseline", {}).get("accuracy", 0)
        
        improvements_over_bad = {}
        improvements_over_baseline = {}
        
        for technique, metrics in all_metrics.items():
            acc = metrics.get("accuracy", 0)
            
            if technique != "bad_prompt" and bad_prompt_acc > 0:
                improvement = ((acc - bad_prompt_acc) / bad_prompt_acc * 100)
                improvements_over_bad[technique] = {
                    "accuracy_improvement_pct": improvement,
                    "absolute_improvement": acc - bad_prompt_acc
                }
            
            if technique not in ["bad_prompt", "baseline"] and baseline_acc > 0:
                improvement = ((acc - baseline_acc) / baseline_acc * 100)
                improvements_over_baseline[technique] = {
                    "accuracy_improvement_pct": improvement,
                    "absolute_improvement": acc - baseline_acc
                }
        
        return {
            "metrics": all_metrics,
            "ranking_by_accuracy": [t[0] for t in by_accuracy],
            "ranking_by_f1": [t[0] for t in by_f1],
            "ranking_by_speed": [t[0] for t in by_latency],
            "improvements_over_bad_prompt": improvements_over_bad,
            "improvements_over_baseline": improvements_over_baseline,
            "best_accuracy": by_accuracy[0][0] if by_accuracy else None,
            "best_f1": by_f1[0][0] if by_f1 else None,
            "fastest": by_latency[0][0] if by_latency else None
        }
    
    def get_error_analysis(self, technique: str) -> List[Dict]:
        """
        Get list of misclassified examples for analysis.
        
        Args:
            technique: The technique to analyze
            
        Returns:
            List of dictionaries with error details
        """
        results = self.results_by_technique.get(technique, [])
        errors = []
        
        for r in results:
            if not r.get("is_correct", True):
                errors.append({
                    "review_id": r.get("review_id"),
                    "review": r.get("review"),
                    "predicted": r.get("classification"),
                    "actual": r.get("ground_truth"),
                    "difficulty": r.get("difficulty"),
                    "response_snippet": r.get("raw_response", "")[:200]
                })
        
        return errors
    
    def print_summary_table(self):
        """Print a formatted summary table."""
        all_metrics = self.get_all_metrics()
        
        print("\n" + "=" * 110)
        print("PROMPT ENGINEERING TECHNIQUES COMPARISON")
        print("=" * 110)
        
        # Header
        print(f"{'Technique':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
              f"{'F1':>10} {'Avg Latency':>12} {'Unknowns':>10}")
        print("-" * 110)
        
        # Order techniques
        from .prompt_templates import TECHNIQUE_ORDER
        
        for technique in TECHNIQUE_ORDER:
            if technique in all_metrics:
                m = all_metrics[technique]
                print(f"{technique.upper():<15} "
                      f"{m['accuracy']*100:>9.1f}% "
                      f"{m['macro_precision']*100:>9.1f}% "
                      f"{m['macro_recall']*100:>9.1f}% "
                      f"{m['macro_f1']*100:>9.1f}% "
                      f"{m['avg_latency']:>10.2f}s "
                      f"{m['unknown_classifications']:>10}")
        
        print("-" * 110)
        
        # Improvements
        comparison = self.compare_techniques()
        improvements_bad = comparison.get("improvements_over_bad_prompt", {})
        improvements_baseline = comparison.get("improvements_over_baseline", {})
        
        print("\nIMPROVEMENT OVER BAD PROMPT:")
        for technique in ["baseline", "reasoning", "cot", "react", "tot"]:
            if technique in improvements_bad:
                imp = improvements_bad[technique]
                print(f"  {technique.upper()}: {imp['accuracy_improvement_pct']:+.1f}% "
                      f"(absolute: {imp['absolute_improvement']*100:+.1f}%)")
        
        print("\nIMPROVEMENT OVER BASELINE:")
        for technique in ["reasoning", "cot", "react", "tot"]:
            if technique in improvements_baseline:
                imp = improvements_baseline[technique]
                print(f"  {technique.upper()}: {imp['accuracy_improvement_pct']:+.1f}% "
                      f"(absolute: {imp['absolute_improvement']*100:+.1f}%)")
        
        print("\n" + "=" * 110)
    
    def save_results(self, filepath: str):
        """Save all results to JSON file."""
        data = {
            "metrics": self.get_all_metrics(),
            "comparison": self.compare_techniques(),
            "raw_results": dict(self.results_by_technique)
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str):
        """Load results from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        if "raw_results" in data:
            self.results_by_technique = defaultdict(list, data["raw_results"])
        
        print(f"Results loaded from {filepath}")


def calculate_accuracy(results: List[Dict]) -> float:
    """Simple accuracy calculation."""
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.get("is_correct", False))
    return correct / len(results)


def calculate_confusion_matrix(results: List[Dict]) -> Dict:
    """Calculate confusion matrix from results."""
    tp = sum(1 for r in results 
            if r.get("classification") == "positive" and r.get("ground_truth") == "positive")
    fp = sum(1 for r in results 
            if r.get("classification") == "positive" and r.get("ground_truth") == "negative")
    fn = sum(1 for r in results 
            if r.get("classification") == "negative" and r.get("ground_truth") == "positive")
    tn = sum(1 for r in results 
            if r.get("classification") == "negative" and r.get("ground_truth") == "negative")
    
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


if __name__ == "__main__":
    # Demo with mock data
    evaluator = Evaluator()
    
    # Simulate some results
    mock_results = {
        "bad_prompt": [
            {"is_correct": True, "classification": "positive", "ground_truth": "positive", "latency": 0.5, "difficulty": "easy"},
            {"is_correct": False, "classification": "positive", "ground_truth": "negative", "latency": 0.6, "difficulty": "easy"},
            {"is_correct": False, "classification": "negative", "ground_truth": "positive", "latency": 0.4, "difficulty": "medium"},
        ],
        "baseline": [
            {"is_correct": True, "classification": "positive", "ground_truth": "positive", "latency": 1.0, "difficulty": "easy"},
            {"is_correct": False, "classification": "positive", "ground_truth": "negative", "latency": 1.1, "difficulty": "easy"},
            {"is_correct": True, "classification": "negative", "ground_truth": "negative", "latency": 0.9, "difficulty": "medium"},
        ],
        "cot": [
            {"is_correct": True, "classification": "positive", "ground_truth": "positive", "latency": 2.5, "difficulty": "easy"},
            {"is_correct": True, "classification": "negative", "ground_truth": "negative", "latency": 2.3, "difficulty": "easy"},
            {"is_correct": True, "classification": "negative", "ground_truth": "negative", "latency": 2.7, "difficulty": "medium"},
        ]
    }
    
    for technique, results in mock_results.items():
        evaluator.add_results(technique, results)
    
    evaluator.print_summary_table()


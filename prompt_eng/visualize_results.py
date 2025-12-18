"""
Visualization Module
====================

Creates charts and graphs comparing prompt engineering techniques.
Generates comprehensive dashboards showing accuracy, latency, and improvements.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
import json
import os


# Color palette - distinctive and visually appealing
COLORS = {
    "bad_prompt": "#95A5A6",  # Gray
    "baseline": "#E74C3C",    # Red
    "reasoning": "#F39C12",   # Orange
    "cot": "#3498DB",         # Blue
    "react": "#2ECC71",       # Green  
    "tot": "#9B59B6"          # Purple
}

TECHNIQUE_NAMES = {
    "bad_prompt": "Bad\nPrompt",
    "baseline": "Baseline\n(Few-Shot)",
    "reasoning": "Reasoning",
    "cot": "Chain of\nThought",
    "react": "ReAct",
    "tot": "Tree of\nThoughts"
}


def create_accuracy_comparison(metrics: Dict, save_path: str = None):
    """Create a bar chart comparing accuracy across techniques."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    accuracies = [metrics.get(t, {}).get("accuracy", 0) * 100 for t in techniques]
    colors = [COLORS.get(t, "#666666") for t in techniques]
    labels = [TECHNIQUE_NAMES.get(t, t) for t in techniques]
    
    x = np.arange(len(techniques))
    bars = ax.bar(x, accuracies, color=colors, width=0.6, edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.annotate(f'{acc:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    # Add progression arrow
    if len(accuracies) > 1:
        ax.annotate('', xy=(len(techniques)-0.5, max(accuracies)+5), 
                    xytext=(0.5, min(accuracies)-5),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=2, ls='--'))
        ax.text(len(techniques)/2, max(accuracies)+8, 'Prompt Quality Improves →', 
                ha='center', fontsize=11, color='gray', style='italic')
    
    ax.set_ylabel('Accuracy (%)', fontsize=14)
    ax.set_xlabel('Prompt Engineering Technique', fontsize=14)
    ax.set_title('Classification Accuracy: Bad Prompt → Advanced Techniques', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_improvement_chart(metrics: Dict, save_path: str = None):
    """Create a chart showing improvement over bad prompt."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    bad_acc = metrics.get("bad_prompt", {}).get("accuracy", 0)
    
    techniques = ["baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    improvements = []
    for t in techniques:
        acc = metrics.get(t, {}).get("accuracy", 0)
        improvement = ((acc - bad_acc) / bad_acc * 100) if bad_acc > 0 else 0
        improvements.append(improvement)
    
    colors = [COLORS.get(t, "#666666") for t in techniques]
    labels = [TECHNIQUE_NAMES.get(t, t) for t in techniques]
    
    x = np.arange(len(techniques))
    bars = ax.bar(x, improvements, color=colors, width=0.6, edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        ax.annotate(f'{imp:+.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5 if height >= 0 else -15),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=12, fontweight='bold')
    
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
    
    ax.set_ylabel('Improvement over Bad Prompt (%)', fontsize=14)
    ax.set_xlabel('Prompt Engineering Technique', fontsize=14)
    ax.set_title('How Much Better Prompts Improve Accuracy', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_latency_comparison(metrics: Dict, save_path: str = None):
    """Create a bar chart comparing latency across techniques."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    latencies = [metrics.get(t, {}).get("avg_latency", 0) for t in techniques]
    colors = [COLORS.get(t, "#666666") for t in techniques]
    labels = [TECHNIQUE_NAMES.get(t, t) for t in techniques]
    
    x = np.arange(len(techniques))
    bars = ax.bar(x, latencies, color=colors, width=0.6, edgecolor='white', linewidth=2)
    
    for bar, lat in zip(bars, latencies):
        height = bar.get_height()
        ax.annotate(f'{lat:.2f}s',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Average Latency (seconds)', fontsize=14)
    ax.set_xlabel('Prompt Engineering Technique', fontsize=14)
    ax.set_title('Response Latency by Prompt Technique (Cost of Better Prompts)', 
                 fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_accuracy_vs_latency(metrics: Dict, save_path: str = None):
    """Create a scatter plot showing accuracy vs latency tradeoff."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    
    for t in techniques:
        m = metrics.get(t, {})
        accuracy = m.get("accuracy", 0) * 100
        latency = m.get("avg_latency", 0)
        
        ax.scatter(latency, accuracy, s=300, c=COLORS.get(t, "#666666"), 
                   edgecolors='white', linewidth=2, 
                   label=TECHNIQUE_NAMES.get(t, t).replace('\n', ' '),
                   zorder=5)
        
        ax.annotate(TECHNIQUE_NAMES.get(t, t).replace('\n', ' '),
                    xy=(latency, accuracy),
                    xytext=(10, 10),
                    textcoords="offset points",
                    fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Average Latency (seconds)', fontsize=14)
    ax.set_ylabel('Accuracy (%)', fontsize=14)
    ax.set_title('Accuracy vs Latency Trade-off\n(Better prompts = Higher accuracy but more time)', 
                 fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=10)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_f1_comparison(metrics: Dict, save_path: str = None):
    """Create a grouped bar chart comparing precision, recall, and F1."""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    labels = [TECHNIQUE_NAMES.get(t, t).replace('\n', ' ') for t in techniques]
    
    precision = [metrics.get(t, {}).get("macro_precision", 0) * 100 for t in techniques]
    recall = [metrics.get(t, {}).get("macro_recall", 0) * 100 for t in techniques]
    f1 = [metrics.get(t, {}).get("macro_f1", 0) * 100 for t in techniques]
    
    x = np.arange(len(techniques))
    width = 0.25
    
    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#3498DB', edgecolor='white')
    bars2 = ax.bar(x, recall, width, label='Recall', color='#E74C3C', edgecolor='white')
    bars3 = ax.bar(x + width, f1, width, label='F1 Score', color='#2ECC71', edgecolor='white')
    
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Score (%)', fontsize=14)
    ax.set_xlabel('Prompt Engineering Technique', fontsize=14)
    ax.set_title('Precision, Recall, and F1 Score Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=12)
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_comprehensive_dashboard(metrics: Dict, save_path: str = None):
    """Create a comprehensive dashboard with multiple charts."""
    fig = plt.figure(figsize=(22, 18))
    
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)
    
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    labels = [TECHNIQUE_NAMES.get(t, t) for t in techniques]
    colors = [COLORS.get(t, "#666666") for t in techniques]
    
    # 1. Accuracy Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    accuracies = [metrics.get(t, {}).get("accuracy", 0) * 100 for t in techniques]
    bars = ax1.bar(range(len(techniques)), accuracies, color=colors, edgecolor='white', linewidth=2)
    for bar, acc in zip(bars, accuracies):
        ax1.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 5), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Classification Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(techniques)))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.grid(axis='y', alpha=0.3)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # 2. Improvement Over Bad Prompt
    ax2 = fig.add_subplot(gs[0, 1])
    bad_acc = metrics.get("bad_prompt", {}).get("accuracy", 0)
    imp_techniques = [t for t in techniques if t != "bad_prompt"]
    improvements = []
    for t in imp_techniques:
        acc = metrics.get(t, {}).get("accuracy", 0)
        imp = ((acc - bad_acc) / bad_acc * 100) if bad_acc > 0 else 0
        improvements.append(imp)
    imp_colors = [COLORS.get(t, "#666666") for t in imp_techniques]
    imp_labels = [TECHNIQUE_NAMES.get(t, t) for t in imp_techniques]
    bars = ax2.bar(range(len(improvements)), improvements, color=imp_colors, edgecolor='white', linewidth=2)
    for bar, imp in zip(bars, improvements):
        ax2.annotate(f'{imp:+.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 5 if imp >= 0 else -15), textcoords="offset points", 
                     ha='center', va='bottom' if imp >= 0 else 'top', fontsize=11, fontweight='bold')
    ax2.axhline(y=0, color='gray', linestyle='-', linewidth=1)
    ax2.set_ylabel('Improvement (%)', fontsize=12)
    ax2.set_title('Improvement Over Bad Prompt', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(improvements)))
    ax2.set_xticklabels(imp_labels, fontsize=9)
    ax2.grid(axis='y', alpha=0.3)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # 3. Latency Comparison
    ax3 = fig.add_subplot(gs[1, 0])
    latencies = [metrics.get(t, {}).get("avg_latency", 0) for t in techniques]
    bars = ax3.bar(range(len(techniques)), latencies, color=colors, edgecolor='white', linewidth=2)
    for bar, lat in zip(bars, latencies):
        ax3.annotate(f'{lat:.2f}s', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 5), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Latency (s)', fontsize=12)
    ax3.set_title('Average Response Latency', fontsize=14, fontweight='bold')
    ax3.set_xticks(range(len(techniques)))
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.grid(axis='y', alpha=0.3)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    # 4. Accuracy vs Latency Scatter
    ax4 = fig.add_subplot(gs[1, 1])
    for t in techniques:
        m = metrics.get(t, {})
        ax4.scatter(m.get("avg_latency", 0), m.get("accuracy", 0) * 100, 
                    s=250, c=COLORS.get(t, "#666666"), edgecolors='white', linewidth=2,
                    label=TECHNIQUE_NAMES.get(t, t).replace('\n', ' '))
    ax4.set_xlabel('Latency (s)', fontsize=12)
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Accuracy vs Latency Trade-off', fontsize=14, fontweight='bold')
    ax4.legend(loc='lower right', fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    
    # 5. F1 Score Comparison
    ax5 = fig.add_subplot(gs[2, 0])
    f1_scores = [metrics.get(t, {}).get("macro_f1", 0) * 100 for t in techniques]
    bars = ax5.bar(range(len(techniques)), f1_scores, color=colors, edgecolor='white', linewidth=2)
    for bar, f1 in zip(bars, f1_scores):
        ax5.annotate(f'{f1:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 5), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')
    ax5.set_ylabel('F1 Score (%)', fontsize=12)
    ax5.set_title('Macro F1 Score', fontsize=14, fontweight='bold')
    ax5.set_xticks(range(len(techniques)))
    ax5.set_xticklabels(labels, fontsize=9)
    ax5.set_ylim(0, 105)
    ax5.grid(axis='y', alpha=0.3)
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    
    # 6. Summary Statistics
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    
    summary_text = "SUMMARY STATISTICS\n" + "-" * 45 + "\n\n"
    
    for t in techniques:
        m = metrics.get(t, {})
        name = TECHNIQUE_NAMES.get(t, t).replace('\n', ' ')
        summary_text += f"> {name}\n"
        summary_text += f"   Accuracy: {m.get('accuracy', 0)*100:.1f}%\n"
        summary_text += f"   F1 Score: {m.get('macro_f1', 0)*100:.1f}%\n"
        summary_text += f"   Latency: {m.get('avg_latency', 0):.2f}s\n\n"
    
    best_acc = max(techniques, key=lambda t: metrics.get(t, {}).get("accuracy", 0))
    summary_text += "-" * 45 + "\n"
    summary_text += f"BEST: {TECHNIQUE_NAMES.get(best_acc, best_acc).replace(chr(10), ' ')}\n"
    
    ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6'))
    
    fig.suptitle('Prompt Engineering Techniques Comparison Dashboard\n'
                 'Demonstrating improvement from bad prompts to advanced techniques', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def create_confusion_matrices(metrics: Dict, save_path: str = None):
    """Create confusion matrices for all techniques."""
    techniques = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
    techniques = [t for t in techniques if t in metrics]
    
    n_techniques = len(techniques)
    cols = 3
    rows = (n_techniques + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if n_techniques > 1 else [axes]
    
    for i, (ax, t) in enumerate(zip(axes, techniques)):
        m = metrics.get(t, {})
        cm = m.get("confusion_matrix", {})
        
        matrix = np.array([
            [cm.get("true_negative", 0), cm.get("false_positive", 0)],
            [cm.get("false_negative", 0), cm.get("true_positive", 0)]
        ])
        
        im = ax.imshow(matrix, cmap='Blues')
        
        for i_row in range(2):
            for j_col in range(2):
                text = ax.text(j_col, i_row, int(matrix[i_row, j_col]), ha="center", va="center", 
                               fontsize=18, fontweight='bold',
                               color="white" if matrix[i_row, j_col] > matrix.max()/2 else "black")
        
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred: Neg', 'Pred: Pos'], fontsize=10)
        ax.set_yticklabels(['True: Neg', 'True: Pos'], fontsize=10)
        ax.set_title(f'{TECHNIQUE_NAMES.get(t, t).replace(chr(10), " ")}', 
                    fontsize=12, fontweight='bold', color=COLORS.get(t, "#666666"))
    
    # Hide empty subplots
    for ax in axes[len(techniques):]:
        ax.axis('off')
    
    fig.suptitle('Confusion Matrices by Technique', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved: {save_path}")
    
    return fig


def generate_all_plots(metrics: Dict, output_dir: str = "plots", parallel: bool = False) -> bool:
    """
    Generate all visualization plots and save them.

    Args:
        metrics: Dictionary containing metrics for all techniques
        output_dir: Directory to save the plots
        parallel: If True, use parallel processing with ThreadPoolExecutor

    Returns:
        True if all plots were generated successfully
    """
    os.makedirs(output_dir, exist_ok=True)

    # Define all plot generation tasks
    plot_tasks: List[Tuple[Callable, str]] = [
        (create_accuracy_comparison, "1_accuracy_comparison.png"),
        (create_improvement_chart, "2_improvement_over_bad_prompt.png"),
        (create_latency_comparison, "3_latency_comparison.png"),
        (create_accuracy_vs_latency, "4_accuracy_vs_latency.png"),
        (create_f1_comparison, "5_f1_comparison.png"),
        (create_confusion_matrices, "6_confusion_matrices.png"),
        (create_comprehensive_dashboard, "7_comprehensive_dashboard.png"),
    ]

    if parallel:
        print(f"\nGenerating visualizations in '{output_dir}/' (parallel mode)...")
        return _generate_plots_parallel(metrics, output_dir, plot_tasks)
    else:
        print(f"\nGenerating visualizations in '{output_dir}/'...")
        return _generate_plots_sequential(metrics, output_dir, plot_tasks)


def _generate_plots_sequential(
    metrics: Dict,
    output_dir: str,
    plot_tasks: List[Tuple[Callable, str]]
) -> bool:
    """Generate plots sequentially (thread-safe for matplotlib)."""
    for plot_func, filename in plot_tasks:
        save_path = os.path.join(output_dir, filename)
        plot_func(metrics, save_path)
        plt.close('all')  # Free memory

    print(f"\nAll plots saved to '{output_dir}/'")
    return True


def _generate_plots_parallel(
    metrics: Dict,
    output_dir: str,
    plot_tasks: List[Tuple[Callable, str]],
    max_workers: Optional[int] = None
) -> bool:
    """
    Generate plots in parallel using ThreadPoolExecutor.

    Note: matplotlib is not fully thread-safe, so we use the 'Agg' backend
    and ensure each thread works with its own figure. For complex plots,
    sequential generation may be preferred.

    Args:
        metrics: Dictionary containing metrics for all techniques
        output_dir: Directory to save the plots
        plot_tasks: List of (function, filename) tuples
        max_workers: Maximum number of parallel threads

    Returns:
        True if all plots were generated successfully
    """
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for thread safety

    if max_workers is None:
        max_workers = min(len(plot_tasks), (multiprocessing.cpu_count() or 1) + 2)

    def generate_single_plot(task: Tuple[Callable, str]) -> str:
        """Generate a single plot and return the filename."""
        plot_func, filename = task
        save_path = os.path.join(output_dir, filename)
        fig = plot_func(metrics, save_path)
        if fig is not None:
            plt.close(fig)
        return filename

    completed = 0
    total = len(plot_tasks)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(generate_single_plot, task): task[1] for task in plot_tasks}

        for future in as_completed(futures):
            filename = future.result()
            completed += 1
            print(f"  Generated {completed}/{total}: {filename}")

    print(f"\nAll {total} plots saved to '{output_dir}/' (parallel)")
    return True


if __name__ == "__main__":
    # Demo with sample data
    sample_metrics = {
        "bad_prompt": {
            "accuracy": 0.55, "macro_precision": 0.52, "macro_recall": 0.54, "macro_f1": 0.53,
            "avg_latency": 0.5,
            "confusion_matrix": {"true_positive": 14, "false_positive": 11, "true_negative": 13, "false_negative": 12}
        },
        "baseline": {
            "accuracy": 0.72, "macro_precision": 0.70, "macro_recall": 0.71, "macro_f1": 0.70,
            "avg_latency": 1.2,
            "confusion_matrix": {"true_positive": 18, "false_positive": 4, "true_negative": 18, "false_negative": 10}
        },
        "reasoning": {
            "accuracy": 0.78, "macro_precision": 0.76, "macro_recall": 0.77, "macro_f1": 0.76,
            "avg_latency": 1.8,
            "confusion_matrix": {"true_positive": 20, "false_positive": 3, "true_negative": 19, "false_negative": 8}
        },
        "cot": {
            "accuracy": 0.84, "macro_precision": 0.83, "macro_recall": 0.84, "macro_f1": 0.83,
            "avg_latency": 2.5,
            "confusion_matrix": {"true_positive": 21, "false_positive": 3, "true_negative": 21, "false_negative": 5}
        },
        "react": {
            "accuracy": 0.87, "macro_precision": 0.86, "macro_recall": 0.87, "macro_f1": 0.86,
            "avg_latency": 3.2,
            "confusion_matrix": {"true_positive": 22, "false_positive": 2, "true_negative": 21, "false_negative": 5}
        },
        "tot": {
            "accuracy": 0.90, "macro_precision": 0.89, "macro_recall": 0.90, "macro_f1": 0.89,
            "avg_latency": 4.5,
            "confusion_matrix": {"true_positive": 23, "false_positive": 2, "true_negative": 22, "false_negative": 3}
        }
    }
    
    generate_all_plots(sample_metrics, "demo_plots")
    plt.show()


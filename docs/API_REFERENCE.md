# API Reference

Complete API documentation for the prompt-eng package.

## Table of Contents
- [movie_reviews_db](#movie_reviews_db)
- [prompt_templates](#prompt_templates)
- [llm_classifier](#llm_classifier)
- [evaluation](#evaluation)
- [visualize_results](#visualize_results)

---

## movie_reviews_db

Module containing the movie reviews database.

### Constants

#### `MOVIE_REVIEWS`
```python
MOVIE_REVIEWS: List[Dict]
```
List of 50 movie reviews with the following structure:
```python
{
    "text": str,        # The review text
    "label": str,       # "positive" or "negative"
    "id": int,          # Unique identifier (1-50)
    "difficulty": str   # "easy", "medium", or "hard"
}
```

### Functions

#### `get_all_reviews()`
```python
def get_all_reviews() -> List[Dict]:
    """Return all movie reviews as a copy."""
```

#### `get_reviews_by_label(label: str)`
```python
def get_reviews_by_label(label: str) -> List[Dict]:
    """
    Return reviews filtered by label.
    
    Args:
        label: "positive" or "negative"
        
    Returns:
        List of matching reviews
    """
```

#### `get_reviews_by_difficulty(difficulty: str)`
```python
def get_reviews_by_difficulty(difficulty: str) -> List[Dict]:
    """
    Return reviews filtered by difficulty.
    
    Args:
        difficulty: "easy", "medium", or "hard"
        
    Returns:
        List of matching reviews
    """
```

#### `get_review_by_id(review_id: int)`
```python
def get_review_by_id(review_id: int) -> Optional[Dict]:
    """
    Return a specific review by ID.
    
    Args:
        review_id: The review ID (1-50)
        
    Returns:
        Review dict or None if not found
    """
```

#### `get_dataset_stats()`
```python
def get_dataset_stats() -> Dict:
    """
    Return statistics about the dataset.
    
    Returns:
        Dict with keys: total, positive, negative, balance, by_difficulty
    """
```

---

## prompt_templates

Module containing prompt templates for all techniques.

### Classes

#### `PromptTemplates`
```python
class PromptTemplates:
    """Collection of prompt templates for sentiment classification."""
```

##### Class Methods

```python
@classmethod
def get_prompt(cls, technique: str, review: str) -> Tuple[str, str]:
    """
    Get the appropriate prompt based on technique name.
    
    Args:
        technique: One of 'bad_prompt', 'baseline', 'reasoning', 
                   'cot', 'react', 'tot'
        review: The movie review text
        
    Returns:
        Tuple of (system_prompt, user_prompt)
        
    Raises:
        ValueError: If technique is unknown
    """

@classmethod
def get_bad_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for bad prompt technique."""

@classmethod
def get_baseline_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for baseline technique."""

@classmethod
def get_reasoning_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for reasoning technique."""

@classmethod
def get_cot_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for Chain of Thought technique."""

@classmethod
def get_react_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for ReAct technique."""

@classmethod
def get_tot_prompt(cls, review: str) -> Tuple[str, str]:
    """Return system and user prompts for Tree of Thoughts technique."""
```

### Constants

#### `TECHNIQUE_ORDER`
```python
TECHNIQUE_ORDER: List[str] = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]
```
Ordered list of techniques from worst to best.

#### `TECHNIQUE_INFO`
```python
TECHNIQUE_INFO: Dict[str, Dict]
```
Information about each technique:
```python
{
    "name": str,              # Display name
    "description": str,       # Brief description
    "complexity": int,        # 0-5 complexity rating
    "expected_tokens": str    # Token usage estimate
}
```

---

## llm_classifier

Module for LLM-based classification.

### Classes

#### `OllamaClassifier`
```python
class OllamaClassifier:
    """Movie review sentiment classifier using Ollama LLM."""
    
    def __init__(self, model: str = "llama3.2", 
                 base_url: str = "http://localhost:11434"):
        """
        Initialize the classifier.
        
        Args:
            model: The Ollama model to use
            base_url: The Ollama API base URL
        """
```

##### Methods

```python
def classify(self, review: str, technique: str = "baseline") -> Dict:
    """
    Classify a movie review using the specified technique.
    
    Args:
        review: The movie review text
        technique: One of 'bad_prompt', 'baseline', 'reasoning', 
                   'cot', 'react', 'tot'
        
    Returns:
        Dict with keys:
        - review: str
        - technique: str
        - classification: str ("positive", "negative", or "unknown")
        - raw_response: str
        - latency: float (seconds)
        - prompt_tokens_estimate: int
        - response_tokens_estimate: int
    """

def classify_batch(self, reviews: List[Dict], technique: str = "baseline",
                   verbose: bool = True) -> List[Dict]:
    """
    Classify a batch of reviews.
    
    Args:
        reviews: List of review dicts with 'text' and 'label' keys
        technique: The prompt technique to use
        verbose: Whether to print progress
        
    Returns:
        List of result dicts (same as classify() plus ground_truth, 
        review_id, difficulty, is_correct)
    """
```

#### `MockClassifier`
```python
class MockClassifier:
    """Mock classifier for testing without Ollama."""
```
Same interface as OllamaClassifier but simulates responses.

### Functions

#### `check_ollama_available(base_url: str)`
```python
def check_ollama_available(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama is running and accessible."""
```

#### `get_available_models(base_url: str)`
```python
def get_available_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Get list of available Ollama models."""
```

---

## evaluation

Module for evaluating classification results.

### Classes

#### `Evaluator`
```python
class Evaluator:
    """Evaluates and compares classification results across techniques."""
```

##### Methods

```python
def add_results(self, technique: str, results: List[Dict]) -> None:
    """Add classification results for a technique."""

def calculate_metrics(self, technique: str) -> Dict:
    """
    Calculate comprehensive metrics for a technique.
    
    Returns:
        Dict with keys:
        - technique, total_samples, correct, accuracy
        - precision_positive, recall_positive, f1_positive
        - precision_negative, recall_negative, f1_negative
        - macro_precision, macro_recall, macro_f1
        - avg_latency, total_latency
        - total_prompt_tokens, total_response_tokens
        - unknown_classifications
        - accuracy_by_difficulty: Dict
        - confusion_matrix: Dict
    """

def get_all_metrics(self) -> Dict[str, Dict]:
    """Calculate metrics for all techniques."""

def compare_techniques(self) -> Dict:
    """
    Compare all techniques and provide summary.
    
    Returns:
        Dict with rankings, improvements, best technique info
    """

def get_error_analysis(self, technique: str) -> List[Dict]:
    """Get list of misclassified examples for analysis."""

def print_summary_table(self) -> None:
    """Print a formatted summary table."""

def save_results(self, filepath: str) -> None:
    """Save all results to JSON file."""

def load_results(self, filepath: str) -> None:
    """Load results from JSON file."""
```

### Functions

#### `calculate_accuracy(results: List[Dict])`
```python
def calculate_accuracy(results: List[Dict]) -> float:
    """Simple accuracy calculation."""
```

#### `calculate_confusion_matrix(results: List[Dict])`
```python
def calculate_confusion_matrix(results: List[Dict]) -> Dict:
    """Calculate confusion matrix from results."""
```

---

## visualize_results

Module for generating visualizations.

### Functions

#### `generate_all_plots(metrics: Dict, output_dir: str)`
```python
def generate_all_plots(metrics: Dict, output_dir: str = "plots") -> bool:
    """
    Generate all visualization plots and save them.
    
    Args:
        metrics: Dictionary with metrics for all techniques
        output_dir: Directory to save plots
        
    Returns:
        True if successful
    """
```

#### Individual Plot Functions
```python
def create_accuracy_comparison(metrics: Dict, save_path: str = None)
def create_improvement_chart(metrics: Dict, save_path: str = None)
def create_latency_comparison(metrics: Dict, save_path: str = None)
def create_accuracy_vs_latency(metrics: Dict, save_path: str = None)
def create_f1_comparison(metrics: Dict, save_path: str = None)
def create_confusion_matrices(metrics: Dict, save_path: str = None)
def create_comprehensive_dashboard(metrics: Dict, save_path: str = None)
```

---

## Usage Examples

### Basic Usage
```python
from prompt_eng import OllamaClassifier, get_all_reviews, Evaluator

# Initialize classifier
classifier = OllamaClassifier(model="llama3.2")

# Get reviews
reviews = get_all_reviews()

# Classify with different techniques
evaluator = Evaluator()
for technique in ["baseline", "cot", "tot"]:
    results = classifier.classify_batch(reviews, technique)
    evaluator.add_results(technique, results)

# Print results
evaluator.print_summary_table()
```

### Single Classification
```python
from prompt_eng import OllamaClassifier

classifier = OllamaClassifier()
result = classifier.classify(
    "This movie was absolutely fantastic!",
    technique="cot"
)
print(f"Classification: {result['classification']}")
print(f"Latency: {result['latency']:.2f}s")
```

### Generate Visualizations
```python
from prompt_eng import generate_all_plots

metrics = evaluator.get_all_metrics()
generate_all_plots(metrics, "my_plots/")
```


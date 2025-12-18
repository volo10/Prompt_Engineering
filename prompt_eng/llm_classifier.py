"""
LLM Classifier using Ollama
===========================

Classifies movie reviews using different prompt engineering techniques.
Supports both real Ollama inference and mock simulation for testing.
"""

import time
import re
import requests
import json
from typing import Dict, List, Optional, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing
from .prompt_templates import PromptTemplates, TECHNIQUE_INFO, TECHNIQUE_ORDER


class OllamaClassifier:
    """Movie review sentiment classifier using Ollama LLM."""
    
    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        """
        Initialize the classifier.
        
        Args:
            model: The Ollama model to use (default: llama3.2)
            base_url: The Ollama API base URL
        """
        self.model = model
        self.base_url = base_url
        self.api_endpoint = f"{base_url}/api/generate"
        
    def _call_ollama(self, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        """
        Make a request to Ollama API.
        
        Returns:
            Tuple of (response_text, latency_seconds)
        """
        start_time = time.time()
        
        # Combine system and user prompts
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        
        payload = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for more deterministic output
                "num_predict": 500   # Limit response length
            }
        }
        
        try:
            response = requests.post(
                self.api_endpoint,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            response_text = result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error calling Ollama: {e}")
            response_text = "ERROR"
            
        latency = time.time() - start_time
        return response_text, latency
    
    def _extract_classification(self, response: str, technique: str) -> str:
        """
        Extract the final classification from the LLM response.
        
        Args:
            response: The full LLM response
            technique: The technique used (affects extraction logic)
            
        Returns:
            'positive', 'negative', or 'unknown'
        """
        response_lower = response.lower()
        
        # For baseline and bad_prompt, expect just 'positive' or 'negative'
        if technique in ["baseline", "bad_prompt"]:
            # Clean and check direct response
            clean_response = response.strip().lower()
            if clean_response in ["positive", "negative"]:
                return clean_response
            # Check for good/bad in bad_prompt responses
            if technique == "bad_prompt":
                if "good" in clean_response and "bad" not in clean_response:
                    return "positive"
                if "bad" in clean_response and "good" not in clean_response:
                    return "negative"
        
        # For structured responses (reasoning, CoT, ReAct, ToT), look for final classification
        patterns = [
            r"final\s*classification[:\s]*(\w+)",
            r"final\s*answer[:\s]*(\w+)",
            r"final\s*verdict[:\s]*(\w+)",
            r"classification[:\s]*(\w+)$",
            r"\*\*(\w+)\*\*\s*$",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_lower, re.MULTILINE | re.IGNORECASE)
            if match:
                extracted = match.group(1).strip()
                if "positive" in extracted:
                    return "positive"
                if "negative" in extracted:
                    return "negative"
        
        # Fallback: Count occurrences of positive/negative in the response
        # Weight towards the end of the response
        last_portion = response_lower[-200:] if len(response_lower) > 200 else response_lower
        
        pos_count = last_portion.count("positive")
        neg_count = last_portion.count("negative")
        
        if pos_count > neg_count:
            return "positive"
        elif neg_count > pos_count:
            return "negative"
        
        # Last resort: check the entire response
        if "positive" in response_lower and "negative" not in response_lower:
            return "positive"
        if "negative" in response_lower and "positive" not in response_lower:
            return "negative"
            
        return "unknown"
    
    def classify(self, review: str, technique: str = "baseline") -> Dict:
        """
        Classify a movie review using the specified technique.
        
        Args:
            review: The movie review text
            technique: One of 'bad_prompt', 'baseline', 'reasoning', 'cot', 'react', 'tot'
            
        Returns:
            Dictionary with classification results
        """
        # Get the appropriate prompts
        system_prompt, user_prompt = PromptTemplates.get_prompt(technique, review)
        
        # Call the LLM
        response, latency = self._call_ollama(system_prompt, user_prompt)
        
        # Extract classification
        classification = self._extract_classification(response, technique)
        
        return {
            "review": review,
            "technique": technique,
            "classification": classification,
            "raw_response": response,
            "latency": latency,
            "prompt_tokens_estimate": len(system_prompt.split()) + len(user_prompt.split()),
            "response_tokens_estimate": len(response.split())
        }
    
    def classify_batch(self, reviews: List[Dict], technique: str = "baseline", 
                      verbose: bool = True) -> List[Dict]:
        """
        Classify a batch of reviews.
        
        Args:
            reviews: List of review dictionaries with 'text' and 'label' keys
            technique: The prompt technique to use
            verbose: Whether to print progress
            
        Returns:
            List of result dictionaries
        """
        results = []
        total = len(reviews)
        
        for i, review in enumerate(reviews):
            if verbose:
                print(f"[{technique.upper()}] Classifying {i+1}/{total}...", end="\r")
            
            result = self.classify(review["text"], technique)
            result["ground_truth"] = review["label"]
            result["review_id"] = review.get("id", i)
            result["difficulty"] = review.get("difficulty", "unknown")
            result["is_correct"] = result["classification"] == review["label"]
            
            results.append(result)
        
        if verbose:
            print(f"[{technique.upper()}] Completed {total} classifications." + " " * 20)

        return results

    def classify_batch_parallel(
        self,
        reviews: List[Dict],
        technique: str = "baseline",
        max_workers: Optional[int] = None,
        verbose: bool = True
    ) -> List[Dict]:
        """
        Classify a batch of reviews using parallel processing with ThreadPoolExecutor.

        Uses multithreading for I/O-bound LLM API calls to significantly improve
        throughput. Each review is classified in a separate thread.

        Args:
            reviews: List of review dictionaries with 'text' and 'label' keys
            technique: The prompt technique to use
            max_workers: Maximum number of parallel threads (default: min(32, cpu_count + 4))
            verbose: Whether to print progress

        Returns:
            List of result dictionaries (order preserved)

        Note:
            Threading is ideal for I/O-bound operations like HTTP API calls to Ollama.
            This typically provides 4-8x speedup compared to sequential processing.
        """
        if max_workers is None:
            # Default worker count optimized for I/O-bound operations
            max_workers = min(32, (multiprocessing.cpu_count() or 1) + 4)

        total = len(reviews)
        results = [None] * total  # Pre-allocate for order preservation
        completed = [0]  # Mutable counter for thread-safe progress tracking

        def classify_single(idx: int, review: Dict) -> Tuple[int, Dict]:
            """Classify a single review and return with its index."""
            result = self.classify(review["text"], technique)
            result["ground_truth"] = review["label"]
            result["review_id"] = review.get("id", idx)
            result["difficulty"] = review.get("difficulty", "unknown")
            result["is_correct"] = result["classification"] == review["label"]
            return idx, result

        if verbose:
            print(f"[{technique.upper()}] Starting parallel classification with {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all classification tasks
            futures = {
                executor.submit(classify_single, i, review): i
                for i, review in enumerate(reviews)
            }

            # Collect results as they complete
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                completed[0] += 1

                if verbose:
                    print(f"[{technique.upper()}] Completed {completed[0]}/{total}...", end="\r")

        if verbose:
            print(f"[{technique.upper()}] Completed {total} classifications (parallel)." + " " * 20)

        return results


class MockClassifier:
    """
    Mock classifier for testing without Ollama.
    Simulates responses with realistic accuracy patterns.
    """
    
    def __init__(self, model: str = "mock"):
        self.model = model
        # Simulated accuracy rates for each technique (showing progression)
        self.accuracy_rates = {
            "bad_prompt": 0.55,    # Barely better than random
            "baseline": 0.72,     # Decent with examples
            "reasoning": 0.78,    # Better with reasoning
            "cot": 0.84,          # Good with structured steps
            "react": 0.87,        # Better with tool simulation
            "tot": 0.90           # Best with multiple paths
        }
        # Simulated latency ranges (min, max) in seconds
        self.latency_ranges = {
            "bad_prompt": (0.3, 0.8),
            "baseline": (0.5, 1.5),
            "reasoning": (1.0, 2.0),
            "cot": (1.5, 3.0),
            "react": (2.0, 4.0),
            "tot": (3.0, 6.0)
        }
    
    def _simulate_response(self, review: str, technique: str, ground_truth: str, 
                          difficulty: str = "easy") -> Dict:
        """Simulate an LLM response based on technique accuracy."""
        import random
        
        # Adjust accuracy based on difficulty
        base_accuracy = self.accuracy_rates.get(technique, 0.7)
        difficulty_penalties = {"easy": 0, "medium": 0.08, "hard": 0.15}
        adjusted_accuracy = base_accuracy - difficulty_penalties.get(difficulty, 0)
        
        # Determine if this prediction will be correct
        is_correct = random.random() < adjusted_accuracy
        
        if is_correct:
            classification = ground_truth
        else:
            classification = "negative" if ground_truth == "positive" else "positive"
        
        # Simulate latency
        min_lat, max_lat = self.latency_ranges.get(technique, (1, 2))
        latency = random.uniform(min_lat, max_lat)
        
        # Generate mock response based on technique
        responses = {
            "bad_prompt": "good" if classification == "positive" else "bad",
            "baseline": classification,
            "reasoning": f"""Let me analyze this review.
The review expresses {classification} sentiment because of the language used.
FINAL CLASSIFICATION: {classification}""",
            "cot": f"""Step-by-step reasoning:
1. Key sentiment words: analyzing the review...
2. Overall tone: examining emotional indicators...
3. Nuances: checking for hidden meanings...
4. Weighing: balancing positive and negative signals...

FINAL CLASSIFICATION: {classification}""",
            "react": f"""Thought 1: Analyzing sentiment words
Action 1: AnalyzeWords()
Observation 1: Found key indicators

Thought 2: Checking overall tone
Action 2: CheckTone()
Observation 2: Tone determined

Thought 3: Detecting sarcasm
Action 3: DetectSarcasm()
Observation 3: Sarcasm analysis complete

Thought 4: Making final verdict
Action 4: FinalVerdict()
Observation 4: Based on analysis

FINAL ANSWER: {classification}""",
            "tot": f"""PATH A - Literal Analysis:
Preliminary classification: {classification}

PATH B - Contextual Analysis:
Preliminary classification: {classification}

PATH C - Nuanced Analysis:
Preliminary classification: {classification}

Path A Score: 7/10
Path B Score: 8/10
Path C Score: 8/10

Selected Path: B
FINAL CLASSIFICATION: {classification}"""
        }
        
        return {
            "review": review,
            "technique": technique,
            "classification": classification,
            "raw_response": responses.get(technique, classification),
            "latency": latency,
            "prompt_tokens_estimate": 50 + (technique not in ["bad_prompt", "baseline"]) * 150,
            "response_tokens_estimate": 10 + (technique not in ["bad_prompt", "baseline"]) * 100
        }
    
    def classify(self, review: str, technique: str = "baseline", 
                ground_truth: str = None, difficulty: str = "easy") -> Dict:
        """Classify a review (mock)."""
        return self._simulate_response(review, technique, ground_truth or "positive", difficulty)
    
    def classify_batch(self, reviews: List[Dict], technique: str = "baseline",
                      verbose: bool = True) -> List[Dict]:
        """Classify a batch of reviews (mock)."""
        results = []
        total = len(reviews)
        
        for i, review in enumerate(reviews):
            if verbose:
                print(f"[{technique.upper()}] Classifying {i+1}/{total}...", end="\r")
            
            result = self._simulate_response(
                review["text"], 
                technique, 
                review["label"],
                review.get("difficulty", "easy")
            )
            result["ground_truth"] = review["label"]
            result["review_id"] = review.get("id", i)
            result["difficulty"] = review.get("difficulty", "unknown")
            result["is_correct"] = result["classification"] == review["label"]
            
            results.append(result)
            
            # Simulate actual time passing (sped up)
            time.sleep(result["latency"] * 0.1)

        if verbose:
            print(f"[{technique.upper()}] Completed {total} classifications." + " " * 20)

        return results

    def classify_batch_parallel(
        self,
        reviews: List[Dict],
        technique: str = "baseline",
        max_workers: Optional[int] = None,
        verbose: bool = True
    ) -> List[Dict]:
        """
        Classify a batch of reviews using parallel processing with ThreadPoolExecutor.

        Uses multithreading for I/O-bound operations. In the mock classifier,
        this simulates the performance improvement of parallel API calls.

        Args:
            reviews: List of review dictionaries with 'text' and 'label' keys
            technique: The prompt technique to use
            max_workers: Maximum number of parallel threads (default: min(32, cpu_count + 4))
            verbose: Whether to print progress

        Returns:
            List of result dictionaries (order preserved)
        """
        if max_workers is None:
            max_workers = min(32, (multiprocessing.cpu_count() or 1) + 4)

        total = len(reviews)
        results = [None] * total
        completed = [0]

        def classify_single(idx: int, review: Dict) -> Tuple[int, Dict]:
            """Classify a single review and return with its index."""
            result = self._simulate_response(
                review["text"],
                technique,
                review["label"],
                review.get("difficulty", "easy")
            )
            result["ground_truth"] = review["label"]
            result["review_id"] = review.get("id", idx)
            result["difficulty"] = review.get("difficulty", "unknown")
            result["is_correct"] = result["classification"] == review["label"]
            # Simulate reduced latency due to parallelism
            time.sleep(result["latency"] * 0.05)
            return idx, result

        if verbose:
            print(f"[{technique.upper()}] Starting parallel classification with {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(classify_single, i, review): i
                for i, review in enumerate(reviews)
            }

            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                completed[0] += 1

                if verbose:
                    print(f"[{technique.upper()}] Completed {completed[0]}/{total}...", end="\r")

        if verbose:
            print(f"[{technique.upper()}] Completed {total} classifications (parallel)." + " " * 20)

        return results


def check_ollama_available(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_available_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Get list of available Ollama models."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
    except requests.exceptions.RequestException:
        pass
    return []


if __name__ == "__main__":
    # Quick test
    print("Checking Ollama availability...")
    
    if check_ollama_available():
        print("✓ Ollama is available!")
        models = get_available_models()
        print(f"Available models: {models}")
        
        classifier = OllamaClassifier()
        
        # Test classification
        test_review = "This movie was absolutely fantastic!"
        print(f"\nTesting with review: '{test_review}'")
        
        for technique in TECHNIQUE_ORDER:
            result = classifier.classify(test_review, technique)
            print(f"\n[{technique.upper()}]")
            print(f"  Classification: {result['classification']}")
            print(f"  Latency: {result['latency']:.2f}s")
    else:
        print("✗ Ollama is not available. Using mock classifier for demo.")
        
        classifier = MockClassifier()
        test_review = "This movie was absolutely fantastic!"
        
        for technique in TECHNIQUE_ORDER:
            result = classifier.classify(test_review, technique, "positive")
            print(f"\n[{technique.upper()}]")
            print(f"  Classification: {result['classification']}")
            print(f"  Latency: {result['latency']:.2f}s")


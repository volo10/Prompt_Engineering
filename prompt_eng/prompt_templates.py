"""
Prompt Templates for Different Prompt Engineering Techniques
=============================================================

Implements 6 techniques demonstrating prompt quality progression:
1. bad_prompt - Poorly written baseline (demonstrates what NOT to do)
2. baseline - Simple few-shot prompting (improved version)
3. reasoning - Explicit reasoning request
4. cot - Chain of Thought (step-by-step)
5. react - Reasoning + Acting (tool simulation)
6. tot - Tree of Thoughts (multiple paths)

This module demonstrates how prompt engineering improves LLM performance
from bad prompts to sophisticated techniques.
"""


class PromptTemplates:
    """Collection of prompt templates for sentiment classification."""
    
    # ============================================================================
    # TECHNIQUE 0: BAD PROMPT - Demonstrates poor prompt writing
    # ============================================================================
    
    BAD_SYSTEM = """classify reviews"""

    BAD_PROMPT = """is this good or bad: {review}"""

    # ============================================================================
    # TECHNIQUE 1: BASELINE - Simple, Improved Prompt with Few-Shot Examples
    # ============================================================================
    
    BASELINE_SYSTEM = """You are an expert movie review sentiment classifier.
Your task is to classify movie reviews as either 'positive' or 'negative'.
You must respond with ONLY one word: either 'positive' or 'negative'.
Do not include any explanation, punctuation, or additional text."""

    BASELINE_FEW_SHOT = """Here are some examples of how to classify movie reviews:

Review: "This film is absolutely incredible, a true masterpiece!"
Classification: positive

Review: "Terrible waste of time, avoid at all costs."
Classification: negative

Review: "The performances were outstanding and the story was captivating."
Classification: positive

Review: "Boring, predictable, and poorly acted throughout."
Classification: negative

Now classify the following review:
Review: "{review}"
Classification:"""

    # ============================================================================
    # TECHNIQUE 2: REASONING - Explicit reasoning before classification
    # ============================================================================
    
    REASONING_SYSTEM = """You are an expert movie review sentiment analyst.
Your task is to classify movie reviews as 'positive' or 'negative'.
You MUST explain your reasoning before providing the final classification.
Think carefully about the sentiment expressed in the review."""

    REASONING_PROMPT = """Analyze the following movie review and classify its sentiment.

Review: "{review}"

Instructions:
1. Read the review carefully
2. Identify whether the overall sentiment is positive or negative
3. Explain your reasoning briefly
4. Provide your final classification

Your reasoning:
[Explain why you think this review is positive or negative]

FINAL CLASSIFICATION: [positive or negative]"""

    # ============================================================================
    # TECHNIQUE 3: CHAIN OF THOUGHT (CoT) - Step-by-step reasoning
    # ============================================================================
    
    COT_SYSTEM = """You are an expert movie review sentiment analyst.
You carefully analyze the language, tone, and overall message of movie reviews.
You provide detailed reasoning before giving your final classification."""

    COT_PROMPT = """Analyze the following movie review and classify it as 'positive' or 'negative'.

FIRST, detail your entire step-by-step reasoning process before giving the final answer:
1. Identify key words and phrases that indicate sentiment
2. Analyze the overall tone (enthusiastic, critical, disappointed, etc.)
3. Consider any nuances, sarcasm, or mixed feelings
4. Weigh the positive vs negative indicators

After your analysis, provide your final classification.

Review: "{review}"

Step-by-step reasoning:
1. Key sentiment words/phrases:
2. Overall tone analysis:
3. Nuances to consider:
4. Weighing indicators:

FINAL CLASSIFICATION (positive or negative):"""

    # ============================================================================
    # TECHNIQUE 4: ReAct - Reasoning and Acting with Tool Use
    # ============================================================================
    
    REACT_SYSTEM = """You are an expert movie review sentiment classifier that uses a systematic Reasoning + Acting approach.
You have access to the following tools:
- AnalyzeWords(): Extracts and categorizes sentiment-bearing words
- CheckTone(): Determines the overall emotional tone
- DetectSarcasm(): Checks for sarcastic or ironic language
- FinalVerdict(): Provides the final classification

You must follow the Thought-Action-Observation pattern for each step."""

    REACT_PROMPT = """Classify the following movie review as 'positive' or 'negative' using the ReAct framework.

Review: "{review}"

Use this format for your analysis:

Thought 1: I need to identify the key sentiment words in this review.
Action 1: AnalyzeWords()
Observation 1: [List positive and negative words found]

Thought 2: Now I need to understand the overall tone.
Action 2: CheckTone()
Observation 2: [Describe the emotional tone]

Thought 3: I should check if there's any sarcasm or irony that might flip the meaning.
Action 3: DetectSarcasm()
Observation 3: [Indicate if sarcasm is detected and its effect]

Thought 4: Based on all observations, I can now make my final classification.
Action 4: FinalVerdict()
Observation 4: [Provide final reasoning]

FINAL ANSWER: [positive or negative]"""

    # ============================================================================
    # TECHNIQUE 5: TREE OF THOUGHTS (ToT) - Multiple paths exploration
    # ============================================================================
    
    TOT_SYSTEM = """You are an expert movie review sentiment classifier that explores multiple interpretations.
You generate multiple possible analyses, evaluate each one, and select the best interpretation.
This helps ensure accurate classification especially for ambiguous or nuanced reviews."""

    TOT_PROMPT = """Classify the following movie review as 'positive' or 'negative' using the Tree of Thoughts approach.

Review: "{review}"

STEP 1 - BRANCHING: Generate 3 distinct interpretations/analysis paths:

PATH A - Literal Analysis:
[Analyze the review taking all words at face value]
Preliminary classification: [positive/negative]

PATH B - Contextual Analysis:
[Consider context, common expressions, and implicit meaning]
Preliminary classification: [positive/negative]

PATH C - Nuanced Analysis:
[Look for sarcasm, irony, mixed feelings, or hidden meanings]
Preliminary classification: [positive/negative]

STEP 2 - SCORING: Rate each path's confidence (1-10):

Path A Score: [X]/10 - [Brief justification]
Path B Score: [X]/10 - [Brief justification]  
Path C Score: [X]/10 - [Brief justification]

STEP 3 - SELECTION: Choose the best path and provide final answer:

Selected Path: [A/B/C]
Reasoning: [Why this path is most reliable]

FINAL CLASSIFICATION: [positive or negative]"""


    # ============================================================================
    # Helper methods to format prompts
    # ============================================================================
    
    @classmethod
    def get_bad_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for bad prompt technique."""
        return (
            cls.BAD_SYSTEM,
            cls.BAD_PROMPT.format(review=review)
        )
    
    @classmethod
    def get_baseline_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for baseline technique."""
        return (
            cls.BASELINE_SYSTEM,
            cls.BASELINE_FEW_SHOT.format(review=review)
        )
    
    @classmethod
    def get_reasoning_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for reasoning technique."""
        return (
            cls.REASONING_SYSTEM,
            cls.REASONING_PROMPT.format(review=review)
        )
    
    @classmethod
    def get_cot_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for Chain of Thought technique."""
        return (
            cls.COT_SYSTEM,
            cls.COT_PROMPT.format(review=review)
        )
    
    @classmethod
    def get_react_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for ReAct technique."""
        return (
            cls.REACT_SYSTEM,
            cls.REACT_PROMPT.format(review=review)
        )
    
    @classmethod
    def get_tot_prompt(cls, review: str) -> tuple:
        """Return system and user prompts for Tree of Thoughts technique."""
        return (
            cls.TOT_SYSTEM,
            cls.TOT_PROMPT.format(review=review)
        )
    
    @classmethod
    def get_prompt(cls, technique: str, review: str) -> tuple:
        """Get the appropriate prompt based on technique name."""
        techniques = {
            "bad_prompt": cls.get_bad_prompt,
            "baseline": cls.get_baseline_prompt,
            "reasoning": cls.get_reasoning_prompt,
            "cot": cls.get_cot_prompt,
            "react": cls.get_react_prompt,
            "tot": cls.get_tot_prompt
        }
        if technique.lower() not in techniques:
            raise ValueError(f"Unknown technique: {technique}. Choose from: {list(techniques.keys())}")
        return techniques[technique.lower()](review)


# Ordered list of techniques from worst to best (for progression visualization)
TECHNIQUE_ORDER = ["bad_prompt", "baseline", "reasoning", "cot", "react", "tot"]

# Technique descriptions for documentation and visualization
TECHNIQUE_INFO = {
    "bad_prompt": {
        "name": "Bad Prompt",
        "description": "Poorly written prompt - unclear, no examples, ambiguous output format",
        "complexity": 0,
        "expected_tokens": "Very Low",
        "issues": [
            "No clear role definition",
            "Ambiguous task description",
            "No output format specification",
            "No examples provided",
            "Uses informal language"
        ]
    },
    "baseline": {
        "name": "Baseline (Few-Shot)",
        "description": "Simple prompt with clear instructions and few-shot examples",
        "complexity": 1,
        "expected_tokens": "Low",
        "improvements_over_bad": [
            "Clear system role",
            "Explicit output format",
            "Few-shot examples",
            "Professional language"
        ]
    },
    "reasoning": {
        "name": "Reasoning",
        "description": "Explicit reasoning request before classification",
        "complexity": 2,
        "expected_tokens": "Medium",
        "improvements_over_baseline": [
            "Forces explanation",
            "Encourages careful analysis",
            "Makes model 'think' before answering"
        ]
    },
    "cot": {
        "name": "Chain of Thought (CoT)",
        "description": "Forces step-by-step reasoning before final answer",
        "complexity": 3,
        "expected_tokens": "Medium-High",
        "improvements_over_reasoning": [
            "Structured numbered steps",
            "Specific analysis categories",
            "Explicit consideration of nuances"
        ]
    },
    "react": {
        "name": "ReAct (Reasoning + Acting)",
        "description": "Structured thought-action-observation loop with tools",
        "complexity": 4,
        "expected_tokens": "High",
        "improvements_over_cot": [
            "Simulates tool usage",
            "Iterative refinement",
            "Clear separation of thought/action/observation"
        ]
    },
    "tot": {
        "name": "Tree of Thoughts (ToT)",
        "description": "Explores multiple interpretation paths and selects best",
        "complexity": 5,
        "expected_tokens": "Very High",
        "improvements_over_react": [
            "Multiple parallel analyses",
            "Self-scoring mechanism",
            "Best path selection"
        ]
    }
}


# Prompt progression demonstration
PROMPT_PROGRESSION = {
    "bad_to_baseline": {
        "title": "From Bad to Baseline",
        "before": "classify reviews\n---\nis this good or bad: {review}",
        "after": """You are an expert movie review sentiment classifier.
Your task is to classify movie reviews as either 'positive' or 'negative'.
You must respond with ONLY one word: either 'positive' or 'negative'.
---
[Examples provided]
Review: "{review}"
Classification:""",
        "improvements": [
            "Added clear system role",
            "Specified exact output format",
            "Added few-shot examples",
            "Professional tone"
        ]
    },
    "baseline_to_reasoning": {
        "title": "From Baseline to Reasoning",
        "improvement": "Added explicit reasoning requirement before classification",
        "key_addition": "Think carefully about the sentiment expressed in the review."
    },
    "reasoning_to_cot": {
        "title": "From Reasoning to CoT",
        "improvement": "Structured the reasoning into numbered steps",
        "key_addition": "FIRST, detail your entire step-by-step reasoning process"
    },
    "cot_to_react": {
        "title": "From CoT to ReAct",
        "improvement": "Added tool simulation with Thought-Action-Observation loop",
        "key_addition": "You have access to tools: AnalyzeWords(), CheckTone(), DetectSarcasm()"
    },
    "react_to_tot": {
        "title": "From ReAct to ToT",
        "improvement": "Added multiple parallel analysis paths with scoring",
        "key_addition": "Generate 3 distinct interpretations, score each 1-10, select best"
    }
}


if __name__ == "__main__":
    # Demo: Show all prompt templates
    sample_review = "This movie was surprisingly good despite the bad trailer."
    
    print("=" * 80)
    print("PROMPT TEMPLATES DEMONSTRATION")
    print("Showing progression from bad prompt to advanced techniques")
    print("=" * 80)
    
    for technique in TECHNIQUE_ORDER:
        info = TECHNIQUE_INFO[technique]
        system, user = PromptTemplates.get_prompt(technique, sample_review)
        print(f"\n{'='*80}")
        print(f"TECHNIQUE: {info['name']} (Complexity: {'★' * (info['complexity'] + 1)})")
        print(f"Description: {info['description']}")
        print(f"{'='*80}")
        print(f"\n[SYSTEM PROMPT]\n{system}")
        print(f"\n[USER PROMPT]\n{user}")
        print("\n")


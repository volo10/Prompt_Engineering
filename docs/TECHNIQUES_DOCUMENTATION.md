# Prompt Engineering Techniques Documentation

This document provides detailed documentation of the prompt engineering techniques implemented in this project.

## Table of Contents
1. [Overview](#overview)
2. [Bad Prompt](#1-bad-prompt)
3. [Baseline (Few-Shot)](#2-baseline-few-shot)
4. [Reasoning](#3-reasoning)
5. [Chain of Thought (CoT)](#4-chain-of-thought-cot)
6. [ReAct](#5-react-reasoning--acting)
7. [Tree of Thoughts (ToT)](#6-tree-of-thoughts-tot)
8. [Progression Summary](#progression-summary)

---

## Overview

This project demonstrates how prompt quality directly impacts LLM performance. We implement 6 techniques of increasing sophistication:

| Technique | Complexity | Purpose |
|-----------|------------|---------|
| Bad Prompt | ★ | Show what NOT to do |
| Baseline | ★★ | Proper few-shot prompting |
| Reasoning | ★★★ | Explicit reasoning request |
| CoT | ★★★★ | Structured step-by-step |
| ReAct | ★★★★★ | Tool-augmented reasoning |
| ToT | ★★★★★★ | Multi-path exploration |

---

## 1. Bad Prompt

### Purpose
Demonstrates common mistakes in prompt engineering to serve as a baseline for comparison.

### Template
```
System: classify reviews
User: is this good or bad: {review}
```

### Issues
- **No clear role definition**: Vague system prompt
- **Ambiguous task**: "good or bad" vs "positive or negative"
- **No output format**: LLM might respond in various ways
- **No examples**: No guidance on expected behavior
- **Informal language**: Lacks professional tone

### Expected Performance
~55% accuracy (barely better than random guessing)

---

## 2. Baseline (Few-Shot)

### Purpose
Shows proper prompt structure with clear instructions and examples.

### Template
```
System:
You are an expert movie review sentiment classifier.
Your task is to classify movie reviews as either 'positive' or 'negative'.
You must respond with ONLY one word: either 'positive' or 'negative'.
Do not include any explanation, punctuation, or additional text.

User:
Here are some examples of how to classify movie reviews:

Review: "This film is absolutely incredible, a true masterpiece!"
Classification: positive

Review: "Terrible waste of time, avoid at all costs."
Classification: negative

[2 more examples...]

Now classify the following review:
Review: "{review}"
Classification:
```

### Improvements over Bad Prompt
- ✅ Clear system role ("expert movie review sentiment classifier")
- ✅ Explicit output format ("ONLY one word")
- ✅ Few-shot examples (4 examples)
- ✅ Professional language
- ✅ Consistent formatting

### Expected Performance
~72% accuracy

---

## 3. Reasoning

### Purpose
Forces the model to explain its reasoning before classification.

### Template
```
System:
You are an expert movie review sentiment analyst.
Your task is to classify movie reviews as 'positive' or 'negative'.
You MUST explain your reasoning before providing the final classification.
Think carefully about the sentiment expressed in the review.

User:
Analyze the following movie review and classify its sentiment.

Review: "{review}"

Instructions:
1. Read the review carefully
2. Identify whether the overall sentiment is positive or negative
3. Explain your reasoning briefly
4. Provide your final classification

Your reasoning:
[Explain why you think this review is positive or negative]

FINAL CLASSIFICATION: [positive or negative]
```

### Key Features
- Requires explanation before answer
- Encourages careful analysis
- Makes model "think" before answering

### Expected Performance
~78% accuracy

---

## 4. Chain of Thought (CoT)

### Purpose
Structures reasoning into explicit numbered steps for systematic analysis.

### Template
```
System:
You are an expert movie review sentiment analyst.
You carefully analyze the language, tone, and overall message of movie reviews.
You provide detailed reasoning before giving your final classification.

User:
Analyze the following movie review and classify it as 'positive' or 'negative'.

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

FINAL CLASSIFICATION (positive or negative):
```

### Key Features
- **Numbered steps**: Clear structure for reasoning
- **Specific categories**: Words, tone, nuances, weighing
- **Explicit instruction**: "FIRST, detail your entire step-by-step reasoning"

### Expected Performance
~84% accuracy

---

## 5. ReAct (Reasoning + Acting)

### Purpose
Combines reasoning with tool-like actions in a structured loop.

### Template
```
System:
You are an expert movie review sentiment classifier that uses a systematic Reasoning + Acting approach.
You have access to the following tools:
- AnalyzeWords(): Extracts and categorizes sentiment-bearing words
- CheckTone(): Determines the overall emotional tone
- DetectSarcasm(): Checks for sarcastic or ironic language
- FinalVerdict(): Provides the final classification

You must follow the Thought-Action-Observation pattern for each step.

User:
Classify the following movie review as 'positive' or 'negative' using the ReAct framework.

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

FINAL ANSWER: [positive or negative]
```

### Key Features
- **Tool simulation**: AnalyzeWords(), CheckTone(), DetectSarcasm()
- **TAO pattern**: Thought → Action → Observation
- **Iterative refinement**: Multiple steps before conclusion

### Expected Performance
~87% accuracy

---

## 6. Tree of Thoughts (ToT)

### Purpose
Explores multiple interpretation paths and selects the best one.

### Template
```
System:
You are an expert movie review sentiment classifier that explores multiple interpretations.
You generate multiple possible analyses, evaluate each one, and select the best interpretation.
This helps ensure accurate classification especially for ambiguous or nuanced reviews.

User:
Classify the following movie review as 'positive' or 'negative' using the Tree of Thoughts approach.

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

FINAL CLASSIFICATION: [positive or negative]
```

### Key Features
- **Branching**: 3 distinct analysis paths
- **Self-evaluation**: Scoring each path 1-10
- **Selection**: Choose best path with justification

### Expected Performance
~90% accuracy

---

## Progression Summary

### From Bad → Baseline
| Aspect | Bad | Baseline |
|--------|-----|----------|
| Role | "classify reviews" | "expert movie review sentiment classifier" |
| Output | Unclear | "ONLY one word: positive or negative" |
| Examples | None | 4 few-shot examples |
| Tone | Informal | Professional |

### From Baseline → Reasoning
- Added: Explicit reasoning requirement
- Added: "Think carefully" instruction
- Result: Model considers before answering

### From Reasoning → CoT
- Added: Numbered step structure
- Added: Specific analysis categories
- Result: Systematic, reproducible reasoning

### From CoT → ReAct
- Added: Tool simulation (AnalyzeWords, CheckTone, DetectSarcasm)
- Added: TAO loop structure
- Result: More thorough, tool-augmented analysis

### From ReAct → ToT
- Added: Multiple parallel paths (Literal, Contextual, Nuanced)
- Added: Self-scoring mechanism
- Added: Path selection with justification
- Result: Most comprehensive analysis, handles edge cases best

---

## Performance vs Cost Trade-off

```
Accuracy:  Bad ← Baseline ← Reasoning ← CoT ← ReAct ← ToT →
Latency:   Bad ← Baseline ← Reasoning ← CoT ← ReAct ← ToT →
Tokens:    Low ←           Medium           → High

Choose based on your needs:
- High throughput, acceptable accuracy: Baseline
- Balanced: CoT
- Maximum accuracy, cost not a concern: ToT
```


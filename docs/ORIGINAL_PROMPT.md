# Original Project Prompt

This document preserves the original prompt that was used to generate this project.

## User Request

```
In PROMPT_ENG dir build the following project on prompt engineer:
Build a db of short sentences of movies reviews and their classification - positive or negative

let ollama llm classify it using prompt and check prompts via 3 methods:
1) simply check what happens when the prompt becomes more well written and clear
2) ask the llm to use reasoning
3) ask the llm to use chain of thoughts
4) ask the llm to use react

show graphs and other metrics to see the improvement using these methods, show it on the big db you will create

Goal - show in the graph how better prompts (using different methods) improved performance and prove what helped and what ruined the prompt
```

## Detailed Specification

```
**GOAL:** Implement a Python testing harness to evaluate four different Prompt Engineering techniques based on the provided theory (CoT, ReAct, Few-Shot/Improvement). The target task is generating a correct, step-by-step solution for multi-step logic/math problems.

**REQUIRED OUTPUT:** A single Python script containing the testing structure, the four prompt templates, and functions to simulate the comparison.

---

### **PHASE 1: Dataset & Baseline (Setup)**

1.  **DATASET MOCK:** Create a function `generate_logic_problems(n=10)` that returns a list of dictionaries. Each dictionary must contain: 
    * `'question'`: A multi-step math or logic word problem (e.g., "If John has 5 apples, throws 2, and finds 3, how many does he have?").
    * `'expected_answer'`: The final correct numerical answer (e.g., 6).
    * `'expected_thought_process'`: The ideal step-by-step reasoning (e.g., "Start with 5. Subtract 2. Add 3.").

2.  **MOCK LLM FUNCTION:** Create a mock function `query_llm(system_prompt, user_query, technique)` that simulates calling the LLM and returns:
    * `'response'`: The generated text.
    * `'is_correct'`: A boolean indicating if the final number is correct.
    * `'latency'`: A random float representing execution time (for comparison).

3.  **EVALUATION FUNCTION:** Create a function `run_evaluation(prompt_template, problems, technique)` that loops through the problems, calls the LLM, and calculates the overall accuracy and average latency for that specific technique.

---

### **PHASE 2: Prompt Implementation (4 Techniques)**

Create the following four prompt templates/strategies within the Python script.

#### **1. BASELINE IMPROVEMENT (Few-Shot)**

* **Template:** A single prompt string that includes a clear **SYSTEM ROLE** (e.g., "You are an expert logical reasoner.") and **3 Few-Shot Examples** (Question, Step-by-Step, Answer).
* **Instruction:** The prompt should instruct the model to immediately return the final answer after the reasoning.

#### **2. CHAIN OF THOUGHT (CoT)**

* **Template:** A prompt that explicitly forces the intermediate step generation.
* **Instruction:** MUST include the phrase: "**FIRST, detail your entire step-by-step reasoning process before giving the final answer. Use numbered steps.**"

#### **3. REACT (Reasoning + Acting)**

* **Template/Logic:** The prompt MUST define the `Search()` tool available to the model. The model's thought process MUST be structured using `Thought:`, `Action: Search("query")`, and `Observation:`.
* **Instruction:** The problem set should include at least one question that requires looking up an external fact (e.g., current date, a simple definition). **Simulate the Action/Observation loop within the `query_llm` mock for this technique.**

#### **4. TREE OF THOUGHTS (ToT) SIMULATION**

* **Template/Logic:** The prompt MUST instruct the model to explore multiple solutions and select the best one.
* **Instruction:** The prompt MUST include the following steps:
    1.  **Generate 3 distinct possible solutions/paths (Branching).**
    2.  **Self-Evaluate each path on a scale of 1 to 10 (Scoring).**
    3.  **State the final chosen path and the corresponding answer.**

---

### **PHASE 3: Execution & Summary**

1.  In the main script, instantiate the logic problems.
2.  Run the evaluation for all four techniques and compare their accuracy and latency, demonstrating that more advanced techniques (CoT, ReAct, ToT) lead to higher accuracy but higher latency/cost.
3.  Print the results in a final summary table.
```

## Additional Requirements (Second Iteration)

```
1) add also a reasoning method

2) add a method of starting with a bad written prompt and improve it

3) add detailed documentation including documentation of the prompt I gave you

4) add unit test 

5) wrap the project as pypackage with pyproject.toml and pycache
```

## Implementation Notes

The project was adapted from the original math/logic problem specification to sentiment classification for movie reviews, as this aligns better with the stated goal of building a "db of short sentences of movies reviews."

### Key Adaptations:
1. **Dataset**: Changed from math problems to movie reviews with positive/negative labels
2. **Task**: Changed from numerical answer extraction to sentiment classification
3. **Evaluation**: Adapted metrics for binary classification (accuracy, precision, recall, F1)
4. **Techniques**: All 4+ techniques implemented as requested

### Techniques Implemented:
1. **Bad Prompt** - Demonstrates what NOT to do (poor instructions, no examples)
2. **Baseline (Few-Shot)** - Clear instructions with examples
3. **Reasoning** - Explicit reasoning request
4. **Chain of Thought (CoT)** - Step-by-step numbered reasoning
5. **ReAct** - Thought-Action-Observation pattern with simulated tools
6. **Tree of Thoughts (ToT)** - Multiple interpretation paths with scoring


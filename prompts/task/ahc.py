"""AHC question rendering from the pinned TTT-Discover environment.

The source prompt and starter are vendored unchanged in examples/ahc/prompt.py.
Parent source is deliberately unfenced, and values are problem-native means.
"""

import warnings


# Preserve the pinned source and its exact string values. Its LaTeX escapes
# warn at import time (DeprecationWarning before Python 3.12, SyntaxWarning
# afterward); silence only those warnings while importing this module.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="invalid escape sequence", category=SyntaxWarning)
    warnings.filterwarnings("ignore", message="invalid escape sequence", category=DeprecationWarning)
    from examples.ahc.prompt import AHC039_PROMPT, AHC058_PROMPT


TARGETS = {"ahc039": 5000, "ahc058": 6_500_000}


def render_chat(messages, *, current_date=None, reasoning_effort="high"):
    """The upstream gpt_oss_high_reasoning wrapper, including its date field."""
    from datetime import datetime

    date = current_date or datetime.now().strftime("%Y-%m-%d")
    system = (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        f"Knowledge cutoff: 2024-06\nCurrent date: {date}\n\nReasoning: {reasoning_effort}\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
    )
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("AHC expects exactly one user question")
    return system + "<|start|>user<|message|>" + messages[0]["content"] + "<|end|><|start|>assistant"


def question(problem, parent, *, target=None, budget_s=2):
    target = TARGETS[problem] if target is None else target
    prompt = AHC039_PROMPT if problem == "ahc039" else AHC058_PROMPT
    state_ctx = "You are iteratively optimizing performance."
    if parent.code and parent.code.strip():
        state_ctx += f"\nHere is the last code we ran:\n{parent.code}"
    else:
        state_ctx += "\nNo previous code available."
    if parent.raw_score is None:
        state_ctx += f"\nTarget performance: {target}"
    else:
        state_ctx += f"\nCurrent performance (higher is better): {parent.raw_score:.6f}"
        state_ctx += (
            f"\nTarget: {target}. Current gap: {target - parent.raw_score:.6f}. "
            "Further improvements will also be generously rewarded."
        )
    # AHC returns stdout="" and construction=[]; diagnostic messages must not
    # be injected into the next prompt or substituted for the raw score.
    return f'''{prompt}

{state_ctx}

Rules:
- You must use cpp20 to solve the problem.
- Define all of your code in one final ```cpp ``` block.
- In your final response, you should only output the code of your program. Do not include any other text.

Try diverse approaches to solve the problem. The best solution will make efficient use of the entire {budget_s:g} second time limit without exceeding it. Think outside the box.
'''

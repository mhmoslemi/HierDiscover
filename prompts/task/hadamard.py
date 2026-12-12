"""SimpleTES Hadamard task adapted to HierDiscover's parent-feedback loop."""

from pathlib import Path


SOURCE_COMMIT = "47d3413da1d85dc24341219d47452d2601e56a57"
PROMPT_REVISION = f"simpletes-{SOURCE_COMMIT}-hadamard29-hierdiscover-v1"
SOURCE_DIR = Path(__file__).resolve().parents[2] / "examples" / "hadamard"
SEED_PROGRAM = (SOURCE_DIR / "init_program.py").read_text()
DESCRIPTION = (SOURCE_DIR / "hadamard_maximal_det_29.txt").read_text().strip()
START_MARKER = "# EVOLVE-BLOCK-START"
END_MARKER = "# EVOLVE-BLOCK-END"
FIXED_SUFFIX = SEED_PROGRAM.split(END_MARKER, 1)[1]


TASK_PROMPT = """You are optimizing a construction for the order-29 maximum determinant problem.

{description}

Evaluation contract:
- Define construct_hadamard_matrix(n=29), returning a NumPy array of shape (29, 29).
- Every entry must be exactly +1 or -1. Invalid output, exceptions, and timeouts receive zero reward.
- The evaluator independently computes the absolute determinant with exact integer arithmetic.
- The score is abs(det(H)) / {normalizer}; higher is better. This is also the training reward.
- Stop the search early enough to return within {timeout:g} seconds, including imports and serialization.
- Evaluation uses {eval_cpus} CPU thread(s), with no GPU access.

{state_ctx}

Return one Python code block containing both markers below and all imports and
helpers needed by construct_hadamard_matrix. Only the marked block is evolved;
the evaluator restores the fixed suffix shown below. No prior matrix is injected
as a runtime global. The previous program and its measured score are the search context.

# EVOLVE-BLOCK-START
# Your imports, helpers, and construct_hadamard_matrix implementation.
# EVOLVE-BLOCK-END

Fixed suffix (preserved by the evaluator):
```python
{fixed_suffix}
```

Explain your strategy briefly, then provide the final program between ```python and ```.
"""


def complete_program(code):
    """Restore the seed's immutable wrapper, also accepting a fenced archive entry."""
    lines = code.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == START_MARKER]
    ends = [i for i, line in enumerate(lines) if line.strip() == END_MARKER]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        # Let the existing sandbox report a candidate code failure, rather than
        # raising in the controller and aborting an entire training batch.
        return "raise ValueError('Expected exactly one complete EVOLVE-BLOCK')\n"
    body = "\n".join(lines[starts[0] + 1:ends[0]])
    return f"{START_MARKER}\n{body}\n{END_MARKER}{FIXED_SUFFIX}"

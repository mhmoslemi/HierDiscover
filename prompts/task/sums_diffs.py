"""Iterative integer-set search with the pinned SimpleTES seed and wrapper."""

from dataclasses import replace
from pathlib import Path

from generation.output_validation import ttt_ac1_program
from prompts.task.hadamard_simpletes_code import EvolveBlockContext, extract_code_detailed
from prompts.utils import render_state_context


SOURCE_COMMIT = "47d3413da1d85dc24341219d47452d2601e56a57"
PROMPT_REVISION = f"simpletes-{SOURCE_COMMIT}-sums-diffs-iterative-v3"
SOURCE_DIR = Path(__file__).resolve().parents[2] / "examples" / "sums_diffs"
SEED_PROGRAM = (SOURCE_DIR / "init_program.py").read_text()
EVOLVE_CONTEXT = EvolveBlockContext.from_program(SEED_PROGRAM)
INIT_EVAL_REPEATS = 16


TASK_PROMPT = """Write a Python search algorithm to improve an integer set A. Put all candidate generation, counting and scoring in the program. Skip proofs and hand calculations.

Maximize C(A) = log(|A+A| / |A|) / log(|A-A| / |A|).
|A+A| and |A-A| count distinct pairwise sums and differences, including pairs with equal elements.

{state}
{starting_point}

Implement `construct_set()` with no arguments. Try one promising search strategy. High scores need large structured sets: aim for several hundred elements (up to 512), by growing the current set or building a new construction. Keep the best set found.
- Inside `construct_set()`, the supplied `_compute_c(values)` scores a list of distinct integers. You may use a faster equivalent score during search.
- Rescoring a large set from scratch is slow. Keep counts of sums and differences and update them when you add or remove one element.
- You have {cpus} and a hard limit of {timeout:g} seconds including startup and verification. Check elapsed time and return early enough to finish safely.
- Return only a flat list of 2 to 512 distinct integers in [-1_000_000, 1_000_000]. The evaluator computes the final score independently.
- No file or network access.

Reply only with one fenced code block tagged `python`. Put all imports, helpers and `def construct_set():` between the exact lines `{start}` and `{end}`. Include both marker lines."""


def build_prompt(parent, *, target, timeout, cpus):
    # The seed is a constant list. Only later parents have a search algorithm to improve.
    code = ""
    if parent.code and parent.code.strip() != SEED_PROGRAM.strip():
        code, _ = extract_code_detailed(parent.code)
    # Use the measured counts below instead of repeating the verifier's stdout.
    state = render_state_context(
        "C(A)", target, replace(parent, code=code or "", observation=""), score_precision=12)
    if parent.construction is not None and len(parent.construction):
        metrics = parent.metrics
        starting_point = (
            "The global list `initial_set` contains the measured parent set. "
            f"|A|={metrics['set_size']}, |A+A|={metrics['sumset_size']}, |A-A|={metrics['diffset_size']}.")
    else:
        starting_point = "The global list `initial_set` is empty. Generate a starting set in your code."
    return TASK_PROMPT.format(
        state=state, starting_point=starting_point, timeout=timeout,
        cpus="1 CPU" if cpus == 1 else f"{cpus} CPUs",
        start=EVOLVE_CONTEXT.start_marker_line, end=EVOLVE_CONTEXT.end_marker_line)


def complete_program(code):
    if (ttt_ac1_program(code) or code).strip() == SEED_PROGRAM.strip():
        return SEED_PROGRAM
    program, _ = extract_code_detailed(code, EVOLVE_CONTEXT)
    if program is None:
        return "raise ValueError('Expected a complete EVOLVE-BLOCK')\n"
    return program

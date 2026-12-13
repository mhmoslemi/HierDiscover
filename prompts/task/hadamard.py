"""Pinned SimpleTES prompt with the hinge-selected parent as its inspiration."""

from pathlib import Path

from prompts.task.hadamard_simpletes_code import EvolveBlockContext, extract_code_detailed
from prompts.task.hadamard_simpletes_templates import (
    GENERATION_PROMPT_TEMPLATE, INSPIRATION_TEMPLATE, FAILURE_PATTERNS_TEMPLATE,
)


SOURCE_COMMIT = "47d3413da1d85dc24341219d47452d2601e56a57"
PROMPT_REVISION = f"simpletes-{SOURCE_COMMIT}-hadamard29-upstream-prompt-v2"
SOURCE_DIR = Path(__file__).resolve().parents[2] / "examples" / "hadamard"
SEED_PROGRAM = (SOURCE_DIR / "init_program.py").read_text()
DESCRIPTION = (SOURCE_DIR / "hadamard_maximal_det_29.txt").read_text()
START_MARKER = "# EVOLVE-BLOCK-START"
END_MARKER = "# EVOLVE-BLOCK-END"
FIXED_SUFFIX = SEED_PROGRAM.split(END_MARKER, 1)[1]
EVOLVE_CONTEXT = EvolveBlockContext.from_program(SEED_PROGRAM)
INIT_EVAL_REPEATS = 16  # SimpleTES EngineConfig default; reduce=max.
METRIC_KEYS = ("determinant_ratio", "abs_determinant", "validity", "eval_time", "combined_score")


def build_prompt(code, score, metrics, timeout=350, *, failure_patterns=None):
    """Render upstream's standard (non-rpucg) template for one hinge parent.

    Only the configured evaluation deadline substitutes task text. No target,
    target gap, custom strategy, stdout, or evaluation-contract prose is added.
    Metric order and float formatting follow SimpleTES.format_inspiration.
    """
    metrics_lines = [f"  {key}: {value:.6f}" if isinstance(value, float)
                     else f"  {key}: {value}" for key, value in metrics.items()]
    inspiration = INSPIRATION_TEMPLATE.format(
        index=1, score=score, metrics_text="\n".join(metrics_lines),
        reflection_block="", code_fence_tag="python", code=code)
    failure_text = ""
    if failure_patterns:
        failure_text = FAILURE_PATTERNS_TEMPLATE.format(failure_lines="\n".join(
            f"  - {error}: {frequency * 100:.1f}%" for error, frequency in failure_patterns.items()))
    return GENERATION_PROMPT_TEMPLATE.format(
        instruction=DESCRIPTION.replace("350 seconds", f"{timeout:g} seconds"),
        start_marker_line=EVOLVE_CONTEXT.start_marker_line,
        end_marker_line=EVOLVE_CONTEXT.end_marker_line,
        language_name="Python", code_fence_tag="python",
        prefix=EVOLVE_CONTEXT.prefix.rstrip("\n"),
        suffix=EVOLVE_CONTEXT.suffix.rstrip("\n"),
        available_packages_text="", policy_context_section="",
        num_inspirations=1, inspirations_text=inspiration, failure_text=failure_text)


def complete_program(code):
    """Restore the seed's immutable wrapper, also accepting a fenced archive entry."""
    # Upstream evaluates and stores the original seed without reconstructing it.
    if code.strip() == SEED_PROGRAM.strip():
        return SEED_PROGRAM
    program, _ = extract_code_detailed(code, EVOLVE_CONTEXT)
    if program is None:
        # Let the existing sandbox report a candidate code failure, rather than
        # raising in the controller and aborting an entire training batch.
        return "raise ValueError('Expected exactly one complete EVOLVE-BLOCK')\n"
    return program

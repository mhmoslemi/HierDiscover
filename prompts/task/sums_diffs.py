"""Pinned SimpleTES task and fixed wrapper with one selected parent."""

from pathlib import Path

from generation.output_validation import ttt_ac1_program
from prompts.task.hadamard_simpletes_code import EvolveBlockContext, extract_code_detailed
from prompts.task.hadamard_simpletes_templates import GENERATION_PROMPT_TEMPLATE, INSPIRATION_TEMPLATE


SOURCE_COMMIT = "47d3413da1d85dc24341219d47452d2601e56a57"
PROMPT_REVISION = f"simpletes-{SOURCE_COMMIT}-sums-diffs-v1"
SOURCE_DIR = Path(__file__).resolve().parents[2] / "examples" / "sums_diffs"
SEED_PROGRAM = (SOURCE_DIR / "init_program.py").read_text()
DESCRIPTION = (SOURCE_DIR / "sums_diffs.txt").read_text()
EVOLVE_CONTEXT = EvolveBlockContext.from_program(SEED_PROGRAM)
INIT_EVAL_REPEATS = 16
METRIC_KEYS = ("c_value", "set_size", "sumset_size", "diffset_size", "sum_ratio",
               "diff_ratio", "validity", "eval_time", "combined_score")


def build_prompt(code, score, metrics, timeout=180):
    lines = [f"  {key}: {value:.6f}" if isinstance(value, float)
             else f"  {key}: {value}" for key, value in metrics.items()]
    inspiration = INSPIRATION_TEMPLATE.format(
        index=1, score=score, metrics_text="\n".join(lines), reflection_block="",
        code_fence_tag="python", code=code)
    return GENERATION_PROMPT_TEMPLATE.format(
        instruction=DESCRIPTION.replace("180 seconds", f"{timeout:g} seconds"),
        start_marker_line=EVOLVE_CONTEXT.start_marker_line,
        end_marker_line=EVOLVE_CONTEXT.end_marker_line,
        language_name="Python", code_fence_tag="python",
        prefix=EVOLVE_CONTEXT.prefix.rstrip("\n"), suffix=EVOLVE_CONTEXT.suffix.rstrip("\n"),
        available_packages_text="", policy_context_section="",
        num_inspirations=1, inspirations_text=inspiration, failure_text="")


def complete_program(code):
    if (ttt_ac1_program(code) or code).strip() == SEED_PROGRAM.strip():
        return SEED_PROGRAM
    program, _ = extract_code_detailed(code, EVOLVE_CONTEXT)
    if program is None:
        return "raise ValueError('Expected a complete EVOLVE-BLOCK')\n"
    return program

"""Format the parent fields used by the shared task messages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prompts import base

if TYPE_CHECKING:
    from problems.base import ParentContext


def render_state_context(metric_name: str, target: float, parent: ParentContext,
                         maximize: bool = True, *,
                         current_value_direction: str | None = None,
                         score_precision: int = 6, starter_program: bool = False,
                         upstream_value_line: bool = False) -> str:
    context = base.STATE_INTRO.format(metric_name=metric_name)
    if parent.code and parent.code.strip():
        code = parent.code
        if not code.startswith("```python\n"):
            code = base.PYTHON_BLOCK.format(code=code)
        context += (base.STARTER_CODE if starter_program else base.LAST_CODE).format(code=code)
    else:
        context += base.NO_CODE

    score = parent.raw_score
    if score is None:
        context += base.TARGET.format(metric_name=metric_name, target=target)
    else:
        if (not starter_program and parent.previous_raw_score is not None
                and parent.construction is not None and len(parent.construction)):
            context += base.BEFORE_AFTER.format(
                metric_name=metric_name, direction="higher" if maximize else "lower",
                before=parent.previous_raw_score, after=score,
                precision=score_precision,
            )
        else:
            if upstream_value_line:
                # TTT-Discover prints this line for every task, also when lower is better.
                starter_program, current_value_direction = False, "higher"
            context += (base.INITIAL_VALUE if starter_program else base.CURRENT_VALUE).format(
                metric_name=metric_name,
                direction=current_value_direction or ("higher" if maximize else "lower"),
                after=score,
                precision=score_precision,
            )
        gap = target - score if maximize else score - target
        context += base.TARGET_GAP.format(
            target=target, gap=gap, precision=score_precision)

    stdout = parent.observation.strip() if parent.observation else ""
    if stdout:
        if len(stdout) > 500:
            stdout = base.TRUNCATED_OUTPUT.format(stdout=stdout[-500:])
        context += base.PREVIOUS_OUTPUT.format(stdout=stdout)
    return context

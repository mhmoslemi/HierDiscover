"""Optical fiber design through the shared program evaluation and archive loop."""

import math

from evaluation import optical_fiber as evaluator
from evaluation.nibi_worker import InfrastructureError
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task import optical_fiber as task
from prompts.utils import render_state_context


class OpticalFiber(Problem):
    name = "optical_fiber"
    entrypoint = "run_optical"
    metric_name = "Final Validation Score"
    maximize = False

    def __init__(self, cfg):
        super().__init__(cfg)
        self.target = task.TARGET if self.target is None else self.target
        if not math.isfinite(self.fail_score) or self.fail_score > 0:
            raise ValueError("optical_fiber fail_score must be finite and <= 0")

    def build_prompt(self, parent: ParentContext):
        context = render_state_context(self.metric_name, self.target, parent, maximize=False)
        return [{"role": "user", "content": task.TASK_PROMPT.format(
            description=task.DESCRIPTION, geometry_api=task.GEOMETRY_API,
            evaluator=task.EVALUATOR, state_ctx=context, rules=task.RULES)}]

    def preprocess(self, code, parent):
        return evaluator.sandbox_program(code, self.cfg.get("sandbox_timeout_s", 3600))

    def score(self, output, stdout):
        result = RewardResult(reward=self.fail_score, stdout=stdout)
        if not isinstance(output, dict) or not isinstance(output.get("ok"), bool):
            result.failure_kind = "code"
            result.msg = "Optical evaluator returned an invalid result"
            return result
        if not output["ok"]:
            result.failure_kind = output.get("failure_kind", "constraint")
            result.msg = str(output.get("error", "optical evaluation failed"))
            if result.failure_kind == "infrastructure":
                raise InfrastructureError(result.msg)
            return result
        try:
            metrics = output["metrics"]
            raw = evaluator.score_metrics(metrics)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            result.failure_kind = "constraint"
            result.msg = f"Incomplete or invalid optical metrics: {error}"
            return result
        result.valid = True
        result.geometry = output.get("geometry")
        result.raw_score = raw
        result.metrics = {
            f"band_{label}_{name}": float(metrics[f"band_{label}_{name}"])
            for label in ("1530", "1570")
            for name in ("loss_dB_km", "hom_extinction_ratio_dB")
        }
        result.metrics["worst_loss_dB_km"] = max(result.metrics[f"band_{label}_loss_dB_km"] for label in ("1530", "1570"))
        result.metrics["worst_hom_extinction_ratio_dB"] = min(result.metrics[f"band_{label}_hom_extinction_ratio_dB"] for label in ("1530", "1570"))
        # Valid rewards are positive, bounded by 1; invalid programs keep fail_score.
        result.reward = 1.0 / (1.0 + raw - evaluator.TARGET)
        result.msg = f"{evaluator.BENCHMARK_VERSION}; Final Validation Score: {raw:.9g}"
        feedback = [f"band_{label}: loss_dB_km={float(metrics[f'band_{label}_loss_dB_km']):.9g}, "
                    f"HOMER_dB={float(metrics[f'band_{label}_hom_extinction_ratio_dB']):.9g}"
                    for label in ("1530", "1570")]
        result.stdout = "\n".join([stdout, *feedback, f"Final Validation Score: {raw:.9g}"]).strip()
        return result

    def seed_states(self):
        return [SeedState(value=0.0, raw_score=None) for _ in range(self.num_seed_states)]

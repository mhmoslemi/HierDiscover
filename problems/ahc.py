"""The two official AHC benchmarks, sharing one C++ evaluator."""

from collections import Counter
import math

from evaluation.ahc_reporting import PUBLIC_CASE_COUNT, format_score
from generation.output_validation import ttt_cpp_program
from problems.base import ParentContext, Problem, RewardResult, SeedState
from prompts.task.ahc import TARGETS, question


class AHC(Problem):
    metric_name = "performance"
    code_language = "cpp"
    source_extension = ".cpp"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.name = self.problem_type = self.cfg.get("problem_type", self.cfg.get("problem"))
        if self.name not in TARGETS:
            raise ValueError("AHC requires problem_type=ahc039 or ahc058")
        self.target = self.cfg.get("target", TARGETS[self.name])
        self.budget_s = float(self.cfg.get("budget_s", 2))
        self.divisor = 1500.0 if self.name == "ahc039" else 3_000_000.0
        self._evaluator = None

    def build_prompt(self, parent):
        return [{"role": "user", "content": question(
            self.name, parent, target=self.target, budget_s=self.budget_s)}]

    def seed_states(self):
        from examples.ahc.prompt import AHC039_BEST_CODE, AHC039_BEST_CODE_VALUE

        code = AHC039_BEST_CODE if self.name == "ahc039" else ""
        raw = float(AHC039_BEST_CODE_VALUE) if self.name == "ahc039" else 0.0
        return [SeedState(code=code, raw_score=raw, value=raw / self.divisor)
                for _ in range(self.num_seed_states)]

    def preprocess(self, code, parent):
        return code

    def score(self, output, stdout=""):
        # This also accepts data transported by the existing remote scorer.
        if not isinstance(output, dict) or "case_results" not in output:
            msg = str((output or {}).get("msg", "Missing AHC case results"))
            kind = "code" if msg.startswith("Invalid code:") else "infrastructure"
            return RewardResult(reward=self.fail_score, raw_score=0.0, msg=msg, failure_kind=kind)
        cases = output["case_results"]
        if len(cases) != PUBLIC_CASE_COUNT:
            raise RuntimeError(f"AHC requires {PUBLIC_CASE_COUNT} results, received {len(cases)}")
        statuses = Counter(case["judge_result"] for case in cases)
        accepted = statuses["ACCEPTED"]
        total = sum(float(case.get("absolute_score", 0.0)) for case in cases)
        raw = total / len(cases)
        if not math.isfinite(raw):
            raise RuntimeError("AHC evaluator returned a non-finite score")
        valid = accepted == len(cases)
        failures = set(statuses) - {"ACCEPTED"}
        kind = ("" if valid else "code" if failures & {"COMPILATION_ERROR", "RUNTIME_ERROR"}
                else "timeout" if "TIME_LIMIT_EXCEEDED" in failures
                else "constraint")
        return RewardResult(
            reward=raw / self.divisor if valid or raw else self.fail_score, raw_score=raw, valid=valid,
            msg=(f"Evaluated on {len(cases)} public test cases. "
                 f"Passed: {accepted}/{len(cases)}. Raw_score: {raw:.4f}; {format_score(raw)}"),
            construction=[], stdout="", failure_kind=kind,
            metrics={"ahc_case_results": cases, "ahc_status_counts": dict(statuses),
                     "ahc_case_count": len(cases), "ahc_sum_score": round(total),
                     "ahc_evaluator": output.get("identity", {})},
        )

    def compute_reward(self, response_text, parent: ParentContext, timeout_s,
                       *, cpu_id=None, memory_limit_bytes=None,
                       final_answer_text=None, on_sandbox_deadline=None):
        text = response_text if final_answer_text is None else final_answer_text
        code = ttt_cpp_program(text)
        if not code:
            return RewardResult(reward=self.fail_score, raw_score=0.0, msg="missing cpp block", failure_kind="code")
        if "int main" not in code.lower() and "void main" not in code.lower():
            return RewardResult(reward=self.fail_score, parsed=True, code=code, raw_score=0.0,
                                msg="Invalid code: missing main function", failure_kind="code")
        from evaluation.ahc import AHCDriverError, get_evaluator

        evaluator = self._evaluator or get_evaluator(self.cfg, cpu_id=cpu_id)
        if on_sandbox_deadline is not None:
            import time
            on_sandbox_deadline(time.monotonic() + timeout_s)
        try:
            output = evaluator.evaluate(self.name, code, timeout_s)
        except TimeoutError as error:
            return RewardResult(reward=self.fail_score, parsed=True, code=code, raw_score=0.0,
                                msg=str(error), failure_kind="timeout")
        except AHCDriverError as error:
            return RewardResult(reward=self.fail_score, parsed=True, code=code,
                                msg=str(error), failure_kind="infrastructure",
                                metrics={"ahc_driver_failed": True})
        finally:
            if on_sandbox_deadline is not None:
                on_sandbox_deadline(None)
        result = self.score(output, "")
        result.parsed = result.ran = True
        result.code = code
        return result

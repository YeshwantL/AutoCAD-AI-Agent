import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, ValidationError

from schemas.spec import DrawingSpec
from src.agent.llm import LLMClient, TokenUsage
from src.compiler.dxf_compiler import compile_spec
from src.critic.linter import CritiqueReport, lint_dxf


class RunReport(BaseModel):
    prompt: str
    assumptions: list[str]
    attempts: int
    retries: int
    usage: dict[str, int]
    passed: bool
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    dxf_path: str
    preview_path: str


def _compile_and_lint(spec: DrawingSpec, dxf_path: Path, preview_path: Path) -> CritiqueReport:
    compile_res = compile_spec(spec, dxf_path)
    report = lint_dxf(dxf_path, preview_path=preview_path, expected_units=spec.units)
    if compile_res.errors:
        audit_errs = [{"code": "dxf_audit", "message": e} for e in compile_res.errors]
        return report.model_copy(update={"passed": False, "errors": audit_errs + report.errors})
    return report


def run_agent(
    prompt: str,
    out_dir: Path,
    client: LLMClient,
    max_retries: int = 2,
) -> RunReport:
    max_retries = min(max(max_retries, 0), 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    dxf_path = out_dir / "drawing.dxf"
    preview_path = out_dir / "preview.png"
    spec_path = out_dir / "spec.json"
    report_path = out_dir / "report.json"

    usage = TokenUsage()
    spec = client.plan(prompt, usage)
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    attempts = 1
    retries = 0
    critique = _compile_and_lint(spec, dxf_path, preview_path)

    while not critique.passed and retries < max_retries:
        retries += 1
        attempts += 1
        try:
            spec = client.patch(spec.model_dump_json(), critique.errors, usage)
            spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            critique = _compile_and_lint(spec, dxf_path, preview_path)
        except ValidationError as exc:
            critique = critique.model_copy(
                update={
                    "passed": False,
                    "errors": [{"code": "spec_validation", "message": str(exc)}],
                }
            )

    run_report = RunReport(
        prompt=prompt,
        assumptions=spec.assumptions,
        attempts=attempts,
        retries=retries,
        usage=usage.to_dict(),
        passed=critique.passed,
        errors=critique.errors,
        warnings=critique.warnings,
        dxf_path=str(dxf_path),
        preview_path=critique.preview_path,
    )
    report_path.write_text(run_report.model_dump_json(indent=2), encoding="utf-8")
    return run_report

import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field, ValidationError

from schemas.spec import DrawingSpec, StrictModel
from src.agent.llm import LLMClient, MockLLMClient, TokenUsage
from src.compiler.dxf_compiler import compile_spec
from src.compiler.presets import get_unit_defaults, load_standards
from src.critic.linter import CritiqueReport, lint_dxf


class PhaseSpec(StrictModel):
    id: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=128)
    goal: str = Field(min_length=1, max_length=512)
    required_checks: list[str] = Field(min_length=1, max_length=16)


class PhasePlan(StrictModel):
    phases: list[PhaseSpec] = Field(min_length=3, max_length=5)


class PhaseRecord(BaseModel):
    phase_id: int
    title: str
    passed: bool
    attempts: int
    entity_count: int
    errors: list[dict[str, Any]]
    spec_path: str
    dxf_path: str
    lint_path: str


class PhasedRunReport(BaseModel):
    prompt: str
    assumptions: list[str]
    phases_planned: int
    phases_completed: int
    blocked_at_phase: int | None
    attempts: int
    usage: dict[str, int]
    passed: bool
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    phase_records: list[PhaseRecord]
    dxf_path: str
    preview_path: str


def decompose(prompt: str, client: LLMClient, usage: TokenUsage) -> PhasePlan:
    standards = load_standards()
    defaults = get_unit_defaults("mm")
    if isinstance(client, MockLLMClient):
        usage.add(prompt_tokens=80, completion_tokens=110)
        has_bolt = "bolt" in prompt.lower() or "flange" in prompt.lower()
        third_goal = (
            "Add mechanical bolt circle on M-FASTENER"
            if has_bolt
            else "Add swing door and window openings on A-DOOR and A-WIN"
        )
        return PhasePlan(
            phases=[
                PhaseSpec(
                    id=1,
                    title="Primary shell",
                    goal=f"Create main room shell using wall_thickness={defaults.wall_thickness}mm",
                    required_checks=["new_entities", "audit_ok", "lint_passed"],
                ),
                PhaseSpec(
                    id=2,
                    title="Secondary space",
                    goal="Add adjacent room or partition zone without overlaps",
                    required_checks=["new_entities", "audit_ok", "lint_passed"],
                ),
                PhaseSpec(
                    id=3,
                    title="Openings or fasteners",
                    goal=third_goal,
                    required_checks=["new_entities", "audit_ok", "lint_passed"],
                ),
                PhaseSpec(
                    id=4,
                    title="Annotations",
                    goal="Add aligned dimension and room label on A-DIM and A-TEXT",
                    required_checks=["new_entities", "audit_ok", "lint_passed"],
                ),
            ]
        )

    schema = PhasePlan.model_json_schema()
    system = (
        "Decompose the CAD prompt into 3 to 5 sequential phases using these standards. "
        "Return JSON only matching schema: " + json.dumps(schema)
    )
    user = json.dumps(
        {
            "prompt": prompt,
            "standards": standards.model_dump(),
            "allowed_checks": ["new_entities", "audit_ok", "lint_passed"],
        }
    )
    chat_fn = getattr(client, "_chat_json", None)
    if callable(chat_fn):
        raw = chat_fn(system, user, usage, schema=schema)
        return PhasePlan.model_validate_json(raw)
    usage.add(prompt_tokens=80, completion_tokens=110)
    return PhasePlan(
        phases=[
            PhaseSpec(
                id=1,
                title="Base layout",
                goal=prompt,
                required_checks=["new_entities", "audit_ok", "lint_passed"],
            ),
            PhaseSpec(
                id=2,
                title="Openings",
                goal="Add doors and windows",
                required_checks=["new_entities", "audit_ok", "lint_passed"],
            ),
            PhaseSpec(
                id=3,
                title="Annotations",
                goal="Add dimensions and text labels",
                required_checks=["new_entities", "audit_ok", "lint_passed"],
            ),
        ]
    )


def _mock_phase_spec(
    prompt: str,
    phase: PhaseSpec,
    committed: DrawingSpec | None,
    usage: TokenUsage,
) -> DrawingSpec:
    usage.add(prompt_tokens=110, completion_tokens=160)
    defaults = get_unit_defaults("mm")
    if committed is None:
        return DrawingSpec.model_validate(
            {
                "name": "phased_cad_layout",
                "units": "mm",
                "assumptions": [
                    f"Interpreted '{prompt}' in metric millimeters (mm)",
                    f"Applied standard wall thickness {defaults.wall_thickness} mm",
                ],
                "layers": [
                    {"name": "A-WALL"},
                    {"name": "A-DOOR"},
                    {"name": "A-WIN"},
                    {"name": "A-DIM"},
                    {"name": "A-TEXT"},
                    {"name": "M-FASTENER"},
                ],
                "macros": [
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 0, "y": 0},
                        "width": 3600,
                        "height": 3200,
                        "wall_thickness": defaults.wall_thickness,
                    }
                ],
            }
        )

    data = committed.model_dump()
    if phase.id == 2:
        data["macros"].append(
            {
                "kind": "room",
                "layer": "A-WALL",
                "origin": {"x": 2400, "y": 0},
                "width": 3600,
                "height": 3200,
                "wall_thickness": defaults.wall_thickness,
            }
        )
    elif phase.id == 3:
        if "bolt" in prompt.lower() or "flange" in prompt.lower():
            data["macros"].append(
                {
                    "kind": "bolt_circle",
                    "layer": "M-FASTENER",
                    "center": {"x": 1800, "y": 1600},
                    "pcd": 400,
                    "bolt_count": 6,
                    "hole_diameter": 24,
                    "start_angle_deg": 0,
                }
            )
        else:
            data["macros"].extend(
                [
                    {
                        "kind": "door",
                        "layer": "A-DOOR",
                        "hinge": {"x": 1400, "y": 3200},
                        "width": defaults.door_width,
                        "angle_deg": 0,
                        "swing": "ccw",
                    },
                    {
                        "kind": "window",
                        "layer": "A-WIN",
                        "origin": {"x": 4500, "y": 75},
                        "width": 1400,
                        "depth": defaults.wall_thickness,
                        "angle_deg": 0,
                    },
                ]
            )
    elif phase.id == 4:
        data["macros"].extend(
            [
                {
                    "kind": "dimension",
                    "layer": "A-DIM",
                    "p1": {"x": 0, "y": 0},
                    "p2": {"x": 3600, "y": 0},
                    "offset": -400,
                    "mode": "aligned",
                },
                {
                    "kind": "text_label",
                    "layer": "A-TEXT",
                    "position": {"x": 1200, "y": 1600},
                    "text": "ZONE 1",
                    "height": 180,
                },
            ]
        )
    return DrawingSpec.model_validate(data)


def _generate_phase_spec(
    prompt: str,
    phase: PhaseSpec,
    committed: DrawingSpec | None,
    last_errors: list[dict[str, Any]],
    client: LLMClient,
    usage: TokenUsage,
) -> DrawingSpec:
    if isinstance(client, MockLLMClient):
        return _mock_phase_spec(prompt, phase, committed, usage)

    chat_fn = getattr(client, "_chat_json", None)
    if callable(chat_fn):
        schema = DrawingSpec.model_json_schema()
        standards = load_standards()
        system = (
            "Update the DrawingSpec JSON to complete ONLY the active phase while preserving "
            "all prior committed macros. Never emit raw DXF/LISP. Schema: " + json.dumps(schema)
        )
        user = json.dumps(
            {
                "prompt": prompt,
                "phase": phase.model_dump(),
                "committed_spec": committed.model_dump() if committed else None,
                "last_errors": last_errors,
                "standards": standards.model_dump(),
            }
        )
        raw = chat_fn(system, user, usage, schema=schema)
        return DrawingSpec.model_validate_json(raw)

    if committed is None:
        return client.plan(prompt, usage)
    return client.patch(committed.model_dump_json(), last_errors, usage)


def _evaluate_phase(
    spec: DrawingSpec,
    dxf_path: Path,
    preview_path: Path,
    prev_entity_count: int,
    phase: PhaseSpec,
) -> CritiqueReport:
    compile_res = compile_spec(spec, dxf_path)
    report = lint_dxf(dxf_path, preview_path=preview_path, expected_units=spec.units)
    errors = list(report.errors)
    if not compile_res.audit_ok:
        errors = [{"code": "dxf_audit", "message": e} for e in compile_res.errors] + errors

    entity_count = int(report.stats.get("entity_count", 0))
    if "new_entities" in phase.required_checks and entity_count <= prev_entity_count:
        errors.append(
            {
                "code": "no_new_entities",
                "message": f"Phase {phase.id} added no new entities (count={entity_count})",
            }
        )
    return report.model_copy(update={"passed": len(errors) == 0, "errors": errors})


def run_phased_agent(
    prompt: str,
    out_dir: Path,
    client: LLMClient,
    max_phase_retries: int = 2,
) -> PhasedRunReport:
    max_phase_retries = min(max(max_phase_retries, 0), 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases_dir = out_dir / "phases"
    phases_dir.mkdir(parents=True, exist_ok=True)

    final_dxf = out_dir / "drawing.dxf"
    final_png = out_dir / "preview.png"
    final_spec = out_dir / "spec.json"
    report_path = out_dir / "report.json"

    usage = TokenUsage()
    plan = decompose(prompt, client, usage)

    committed: DrawingSpec | None = None
    prev_entity_count = 0
    total_attempts = 0
    blocked_at: int | None = None
    records: list[PhaseRecord] = []
    last_critique: CritiqueReport | None = None

    for phase in plan.phases:
        p_spec_path = phases_dir / f"phase_{phase.id:02d}_spec.json"
        p_dxf_path = phases_dir / f"phase_{phase.id:02d}.dxf"
        p_lint_path = phases_dir / f"phase_{phase.id:02d}_lint.json"
        p_png_path = phases_dir / f"phase_{phase.id:02d}.png"

        phase_attempts = 1
        total_attempts += 1
        last_errors: list[dict[str, Any]] = []
        candidate: DrawingSpec | None = None

        try:
            candidate = _generate_phase_spec(prompt, phase, committed, last_errors, client, usage)
            critique = _evaluate_phase(candidate, p_dxf_path, p_png_path, prev_entity_count, phase)
        except ValidationError as exc:
            critique = CritiqueReport(
                passed=False,
                errors=[{"code": "spec_validation", "message": str(exc)}],
                warnings=[],
                stats={"entity_count": prev_entity_count},
                preview_path=str(p_png_path),
            )

        retries = 0
        while not critique.passed and retries < max_phase_retries:
            retries += 1
            phase_attempts += 1
            total_attempts += 1
            last_errors = critique.errors
            try:
                if candidate is not None:
                    candidate = client.patch(candidate.model_dump_json(), last_errors, usage)
                else:
                    candidate = _generate_phase_spec(
                        prompt, phase, committed, last_errors, client, usage
                    )
                critique = _evaluate_phase(
                    candidate, p_dxf_path, p_png_path, prev_entity_count, phase
                )
            except ValidationError as exc:
                critique = critique.model_copy(
                    update={
                        "passed": False,
                        "errors": [{"code": "spec_validation", "message": str(exc)}],
                    }
                )

        last_critique = critique
        p_lint_path.write_text(critique.model_dump_json(indent=2), encoding="utf-8")
        if candidate is not None:
            p_spec_path.write_text(candidate.model_dump_json(indent=2), encoding="utf-8")

        entity_count = int(critique.stats.get("entity_count", prev_entity_count))
        records.append(
            PhaseRecord(
                phase_id=phase.id,
                title=phase.title,
                passed=critique.passed,
                attempts=phase_attempts,
                entity_count=entity_count,
                errors=critique.errors,
                spec_path=str(p_spec_path),
                dxf_path=str(p_dxf_path),
                lint_path=str(p_lint_path),
            )
        )

        if p_dxf_path.is_file():
            shutil.copy2(p_dxf_path, final_dxf)
        if p_png_path.is_file():
            shutil.copy2(p_png_path, final_png)

        if not critique.passed:
            blocked_at = phase.id
            break

        committed = candidate
        prev_entity_count = entity_count
        if committed is not None:
            final_spec.write_text(committed.model_dump_json(indent=2), encoding="utf-8")

    completed = sum(1 for r in records if r.passed)
    overall_passed = blocked_at is None and completed == len(plan.phases)
    assumptions = committed.assumptions if committed is not None else []
    errors = last_critique.errors if last_critique is not None and not overall_passed else []
    warnings = last_critique.warnings if last_critique is not None else []

    report = PhasedRunReport(
        prompt=prompt,
        assumptions=assumptions,
        phases_planned=len(plan.phases),
        phases_completed=completed,
        blocked_at_phase=blocked_at,
        attempts=total_attempts,
        usage=usage.to_dict(),
        passed=overall_passed,
        errors=errors,
        warnings=warnings,
        phase_records=records,
        dxf_path=str(final_dxf),
        preview_path=str(final_png),
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report

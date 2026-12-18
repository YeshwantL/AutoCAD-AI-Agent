import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from schemas.spec import DrawingSpec, Unit
from src.agent import MockLLMClient, run_agent
from src.compiler.dxf_compiler import compile_spec
from src.critic.linter import lint_dxf

app = FastAPI(title="AutoCAD Agent API")


class CompileRequest(BaseModel):
    spec: DrawingSpec
    out_path: str = "out/api/drawing.dxf"


class LintRequest(BaseModel):
    dxf_path: str
    out_dir: str = "out/api"
    expected_units: Unit | None = None


class MockAgentRequest(BaseModel):
    prompt: str = Field(min_length=1)
    out_dir: str = "out/api_mock"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/compile")
def compile_endpoint(req: CompileRequest) -> dict[str, Any]:
    res = compile_spec(req.spec, Path(req.out_path))
    return {
        "output_path": str(res.output_path),
        "units": res.units,
        "audit_ok": res.audit_ok,
        "errors": res.errors,
        "fixes": res.fixes,
        "entity_counts_by_layer": res.entity_counts_by_layer,
    }


@app.post("/lint")
def lint_endpoint(req: LintRequest) -> dict[str, Any]:
    src = Path(req.dxf_path)
    if not src.is_file():
        raise HTTPException(status_code=404, detail=f"DXF not found: {req.dxf_path}")
    preview = Path(req.out_dir) / f"{src.stem}.png"
    return lint_dxf(src, preview_path=preview, expected_units=req.expected_units).model_dump()


@app.post("/agent/mock")
def agent_mock_endpoint(req: MockAgentRequest) -> dict[str, Any]:
    return run_agent(prompt=req.prompt, out_dir=Path(req.out_dir), client=MockLLMClient()).model_dump()

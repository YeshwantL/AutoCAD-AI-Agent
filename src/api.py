import sys
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from schemas.spec import DrawingSpec, Unit
from src.agent import MockLLMClient, OpenAICompatClient, run_agent, run_phased_agent
from src.bridge import AutoCADScriptBridge
from src.compiler.dxf_compiler import compile_spec
from src.critic.linter import lint_dxf

OUT_ROOT = (ROOT / "out").resolve()
STATIC_INDEX = ROOT / "src" / "static" / "index.html"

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


class AgentRunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    mode: Literal["mock", "live"] = "mock"
    phased: bool = True
    bridge_scr: bool = True


def _artifact_url(file_path: Path) -> str | None:
    resolved = file_path.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(OUT_ROOT):
        return None
    rel = resolved.relative_to(OUT_ROOT).as_posix()
    return f"/artifact?path={quote(rel)}"


@app.get("/")
def index() -> FileResponse:
    if not STATIC_INDEX.is_file():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(STATIC_INDEX)


@app.get("/artifact")
def get_artifact(path: str) -> FileResponse:
    target = (OUT_ROOT / path).resolve()
    if not target.is_relative_to(OUT_ROOT) or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(target)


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


@app.post("/agent/run")
def agent_run_endpoint(req: AgentRunRequest) -> dict[str, Any]:
    run_dir = OUT_ROOT / "ui_latest"
    client = MockLLMClient() if req.mode == "mock" else OpenAICompatClient()
    if req.phased:
        report = run_phased_agent(prompt=req.prompt, out_dir=run_dir, client=client)
    else:
        report = run_agent(prompt=req.prompt, out_dir=run_dir, client=client)

    scr_path: Path | None = None
    dxf_path = Path(report.dxf_path)
    if req.bridge_scr and dxf_path.is_file():
        scr_res = AutoCADScriptBridge().execute(dxf_path, run_dir / "bridge")
        if scr_res.output_path:
            scr_path = Path(scr_res.output_path)

    return {
        "report": report.model_dump(),
        "urls": {
            "dxf": _artifact_url(dxf_path),
            "preview": _artifact_url(Path(report.preview_path)),
            "spec": _artifact_url(run_dir / "spec.json"),
            "report": _artifact_url(run_dir / "report.json"),
            "scr": _artifact_url(scr_path) if scr_path else None,
        },
    }

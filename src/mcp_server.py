import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from pydantic import ValidationError

from schemas.spec import DrawingSpec
from src.agent import MockLLMClient, run_agent
from src.bridge import AutoCADScriptBridge, ODAConverterBridge
from src.compiler.dxf_compiler import compile_spec
from src.critic.linter import lint_dxf as run_lint_dxf

mcp = MCPServer("autocad-agent")


@mcp.tool()
def validate_spec(spec_json: str) -> dict[str, Any]:
    try:
        spec = DrawingSpec.model_validate_json(spec_json)
        return {"valid": True, "spec": spec.model_dump(), "errors": []}
    except ValidationError as exc:
        return {"valid": False, "spec": None, "errors": exc.errors()}


@mcp.tool()
def compile_dxf(spec_json: str, out_path: str = "out/drawing.dxf") -> dict[str, Any]:
    spec = DrawingSpec.model_validate_json(spec_json)
    res = compile_spec(spec, Path(out_path))
    return {
        "output_path": str(res.output_path),
        "units": res.units,
        "audit_ok": res.audit_ok,
        "errors": res.errors,
        "fixes": res.fixes,
        "entity_counts_by_layer": res.entity_counts_by_layer,
    }


@mcp.tool()
def lint_dxf(dxf_path: str, out_dir: str = "out") -> dict[str, Any]:
    src = Path(dxf_path)
    preview = Path(out_dir) / f"{src.stem}.png"
    return run_lint_dxf(src, preview_path=preview).model_dump()


@mcp.tool()
def run_agent_mock(prompt: str, out_dir: str = "out") -> dict[str, Any]:
    return run_agent(prompt=prompt, out_dir=Path(out_dir), client=MockLLMClient()).model_dump()


@mcp.tool()
def export_bridge(
    dxf_path: str,
    out_dir: str = "out/bridge",
    mode: str = "all",
) -> dict[str, Any]:
    src = Path(dxf_path)
    target_dir = Path(out_dir)
    results: dict[str, Any] = {}
    if mode in {"scr", "all"}:
        results["scr"] = AutoCADScriptBridge().execute(src, target_dir).model_dump()
    if mode in {"oda", "all"}:
        results["oda"] = ODAConverterBridge().execute(src, target_dir).model_dump()
    if not results:
        raise ValueError("mode must be 'scr', 'oda', or 'all'")
    return results


if __name__ == "__main__":
    mcp.run(transport="stdio")

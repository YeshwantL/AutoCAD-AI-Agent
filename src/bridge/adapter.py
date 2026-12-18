import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ezdxf
from ezdxf.entities import DXFEntity
from pydantic import BaseModel


class BridgeResult(BaseModel):
    mode: str
    ok: bool
    status: str
    output_path: str | None = None
    command: list[str] = []
    script_preview: str | None = None


class CADBridge(Protocol):
    def execute(self, dxf_path: Path, out_dir: Path) -> BridgeResult: ...


@dataclass
class ODAConverterBridge:
    binary: str = field(
        default_factory=lambda: os.environ.get("ODA_CONVERTER_BIN", "ODAFileConverter")
    )
    dwg_version: str = "ACAD2018"
    dry_run: bool = False

    def execute(self, dxf_path: Path, out_dir: Path) -> BridgeResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        target_dwg = out_dir / dxf_path.with_suffix(".dwg").name
        resolved = shutil.which(self.binary)
        cmd = [
            resolved or self.binary,
            str(dxf_path.parent.resolve()),
            str(out_dir.resolve()),
            self.dwg_version,
            "DWG",
            "0",
            "1",
            dxf_path.name,
        ]
        if resolved is None:
            return BridgeResult(
                mode="oda_dwg",
                ok=True,
                status="skipped_missing_binary",
                output_path=str(target_dwg),
                command=cmd,
            )
        if self.dry_run:
            return BridgeResult(
                mode="oda_dwg",
                ok=True,
                status="dry_run",
                output_path=str(target_dwg),
                command=cmd,
            )
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        ok = proc.returncode == 0 and target_dwg.exists()
        return BridgeResult(
            mode="oda_dwg",
            ok=ok,
            status="converted" if ok else f"failed_exit_{proc.returncode}",
            output_path=str(target_dwg),
            command=cmd,
        )


def _fmt_pt(x: float, y: float) -> str:
    return f"{x:.3f},{y:.3f}"


def _entity_commands(entity: DXFEntity) -> list[str]:
    kind = entity.dxftype()
    if kind == "LWPOLYLINE":
        pts = [_fmt_pt(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
        if not pts:
            return []
        end_tok = "_C" if entity.closed else ""
        return ["_PLINE", *pts, end_tok]
    if kind == "LINE":
        s = entity.dxf.start
        e = entity.dxf.end
        return ["_LINE", _fmt_pt(s.x, s.y), _fmt_pt(e.x, e.y), ""]
    if kind == "CIRCLE":
        c = entity.dxf.center
        return ["_CIRCLE", _fmt_pt(c.x, c.y), f"{float(entity.dxf.radius):.3f}"]
    if kind == "ARC":
        c = entity.dxf.center
        r = float(entity.dxf.radius)
        a1 = radians(float(entity.dxf.start_angle))
        a2 = radians(float(entity.dxf.end_angle))
        p1 = _fmt_pt(c.x + r * cos(a1), c.y + r * sin(a1))
        p2 = _fmt_pt(c.x + r * cos(a2), c.y + r * sin(a2))
        return ["_ARC", "_C", _fmt_pt(c.x, c.y), p1, p2]
    return []


@dataclass
class AutoCADScriptBridge:
    def execute(self, dxf_path: Path, out_dir: Path) -> BridgeResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        doc = ezdxf.readfile(dxf_path)
        msp = doc.modelspace()

        lines: list[str] = ["UNDO BE"]
        active_layer: str | None = None

        for entity in msp:
            layer_name = entity.dxf.layer
            if layer_name != active_layer:
                layer_obj = doc.layers.get(layer_name)
                color = int(layer_obj.color) if layer_obj is not None else 7
                lines.extend(["-LAYER", "M", layer_name, "C", str(color), layer_name, ""])
                active_layer = layer_name
            lines.extend(_entity_commands(entity))

        lines.append("UNDO E")
        script_text = "\n".join(lines) + "\n"

        scr_path = out_dir / dxf_path.with_suffix(".scr").name
        scr_path.write_text(script_text, encoding="utf-8")

        return BridgeResult(
            mode="autocad_scr",
            ok=True,
            status="generated",
            output_path=str(scr_path),
            script_preview=script_text,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dxf_path", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("out/bridge"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dwg_res = ODAConverterBridge(dry_run=args.dry_run).execute(args.dxf_path, args.out_dir)
    scr_res = AutoCADScriptBridge().execute(args.dxf_path, args.out_dir)
    print("DWG:", dwg_res.model_dump_json())
    print("SCR_STATUS:", scr_res.status, scr_res.output_path)
    print(scr_res.script_preview)

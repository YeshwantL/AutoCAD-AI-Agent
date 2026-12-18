from dataclasses import dataclass
from collections import Counter
from math import cos, hypot, radians, sin
from pathlib import Path
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ezdxf
from ezdxf import bbox as dxf_bbox
from ezdxf import units as dxf_units
from ezdxf.document import Drawing
from ezdxf.layouts import Modelspace

from schemas.spec import (
    BoltCircleMacro,
    DimensionMacro,
    DoorMacro,
    DrawingSpec,
    Macro,
    RoomMacro,
    TextLabelMacro,
    Unit,
    WallMacro,
    WindowMacro,
)
from src.compiler.presets import get_layer_style, load_standards

UNIT_MAP: dict[Unit, int] = {
    "mm": dxf_units.MM,
    "cm": dxf_units.CM,
    "m": dxf_units.M,
    "in": dxf_units.IN,
}

METRIC_UNITS = {"mm", "cm", "m"}


@dataclass(frozen=True)
class CompileResult:
    output_path: Path
    units: Unit
    audit_ok: bool
    errors: list[str]
    fixes: list[str]
    entity_counts_by_layer: dict[str, int]


def _setup_layers(doc: Drawing, spec: DrawingSpec) -> None:
    standards = load_standards()
    for layer in spec.layers:
        if layer.name in standards.layers:
            style = get_layer_style(layer.name)
            color = style.color
            raw_linetype = style.linetype
            lineweight = style.lineweight
        else:
            color = layer.color
            raw_linetype = layer.linetype
            lineweight = get_layer_style(layer.name).lineweight
        linetype = raw_linetype if raw_linetype in doc.linetypes else "CONTINUOUS"
        if layer.name in doc.layers:
            entry = doc.layers.get(layer.name)
            entry.color = color
            entry.dxf.linetype = linetype
        else:
            entry = doc.layers.add(layer.name, color=color, linetype=linetype)
        entry.dxf.lineweight = lineweight


def _compile_room(msp: Modelspace, macro: RoomMacro) -> None:
    x, y = macro.origin.x, macro.origin.y
    w, h, t = macro.width, macro.height, macro.wall_thickness
    attrs = {"layer": macro.layer}
    outer = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    msp.add_lwpolyline(outer, close=True, dxfattribs=attrs)
    if 2 * t < min(w, h):
        inner = [(x + t, y + t), (x + w - t, y + t), (x + w - t, y + h - t), (x + t, y + h - t)]
        msp.add_lwpolyline(inner, close=True, dxfattribs=attrs)


def _compile_wall(msp: Modelspace, macro: WallMacro) -> None:
    dx = macro.end.x - macro.start.x
    dy = macro.end.y - macro.start.y
    length = hypot(dx, dy)
    nx = -dy / length
    ny = dx / length
    ht = macro.thickness / 2.0
    pts = [
        (macro.start.x + nx * ht, macro.start.y + ny * ht),
        (macro.end.x + nx * ht, macro.end.y + ny * ht),
        (macro.end.x - nx * ht, macro.end.y - ny * ht),
        (macro.start.x - nx * ht, macro.start.y - ny * ht),
    ]
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": macro.layer})


def _add_opening_wipeout(
    msp: Modelspace,
    ox: float,
    oy: float,
    width: float,
    depth: float,
    angle_deg: float,
) -> None:
    rad = radians(angle_deg)
    ux, uy = cos(rad), sin(rad)
    nx, ny = -uy, ux
    hd = depth / 2.0
    pts = [
        (ox + nx * hd, oy + ny * hd),
        (ox + ux * width + nx * hd, oy + uy * width + ny * hd),
        (ox + ux * width - nx * hd, oy + uy * width - ny * hd),
        (ox - nx * hd, oy - ny * hd),
    ]
    msp.add_wipeout(pts, dxfattribs={"layer": "0"})


def _compile_door(msp: Modelspace, macro: DoorMacro) -> None:
    hx, hy = macro.hinge.x, macro.hinge.y
    _add_opening_wipeout(msp, hx, hy, macro.width, 220.0, macro.angle_deg)
    attrs = {"layer": macro.layer}
    if macro.swing == "ccw":
        leaf_deg = (macro.angle_deg + 90.0) % 360.0
        start_arc = macro.angle_deg
        end_arc = macro.angle_deg + 90.0
    else:
        leaf_deg = (macro.angle_deg - 90.0) % 360.0
        start_arc = macro.angle_deg - 90.0
        end_arc = macro.angle_deg
    leaf_rad = radians(leaf_deg)
    tip = (hx + macro.width * cos(leaf_rad), hy + macro.width * sin(leaf_rad))
    msp.add_line((hx, hy), tip, dxfattribs=attrs)
    msp.add_arc((hx, hy), radius=macro.width, start_angle=start_arc, end_angle=end_arc, dxfattribs=attrs)


def _compile_bolt_circle(msp: Modelspace, macro: BoltCircleMacro) -> None:
    cx, cy = macro.center.x, macro.center.y
    pitch_r = macro.pcd / 2.0
    hole_r = macro.hole_diameter / 2.0
    attrs = {"layer": macro.layer}
    msp.add_circle((cx, cy), radius=pitch_r, dxfattribs=attrs)
    step = 360.0 / macro.bolt_count
    for i in range(macro.bolt_count):
        theta = radians(macro.start_angle_deg + i * step)
        bx = cx + pitch_r * cos(theta)
        by = cy + pitch_r * sin(theta)
        msp.add_circle((bx, by), radius=hole_r, dxfattribs=attrs)


def _compile_window(msp: Modelspace, macro: WindowMacro) -> None:
    rad = radians(macro.angle_deg)
    ux, uy = cos(rad), sin(rad)
    nx, ny = -uy, ux
    hd = macro.depth / 2.0
    ox, oy = macro.origin.x, macro.origin.y
    _add_opening_wipeout(msp, ox, oy, macro.width, macro.depth + 20.0, macro.angle_deg)
    p0 = (ox + nx * hd, oy + ny * hd)
    p1 = (ox + ux * macro.width + nx * hd, oy + uy * macro.width + ny * hd)
    p2 = (ox + ux * macro.width - nx * hd, oy + uy * macro.width - ny * hd)
    p3 = (ox - nx * hd, oy - ny * hd)
    attrs = {"layer": macro.layer}
    msp.add_line(p0, p1, dxfattribs=attrs)
    msp.add_line(p1, p2, dxfattribs=attrs)
    msp.add_line(p2, p3, dxfattribs=attrs)
    msp.add_line(p3, p0, dxfattribs=attrs)
    msp.add_line((ox, oy), (ox + ux * macro.width, oy + uy * macro.width), dxfattribs=attrs)


def _compile_dimension(msp: Modelspace, macro: DimensionMacro) -> None:
    p1 = (macro.p1.x, macro.p1.y)
    p2 = (macro.p2.x, macro.p2.y)
    attrs = {"layer": macro.layer}
    if macro.mode == "aligned":
        dim = msp.add_aligned_dim(p1=p1, p2=p2, distance=macro.offset, dxfattribs=attrs)
    else:
        rad = radians(macro.angle_deg + 90.0)
        base = (p1[0] + macro.offset * cos(rad), p1[1] + macro.offset * sin(rad))
        dim = msp.add_linear_dim(base=base, p1=p1, p2=p2, angle=macro.angle_deg, dxfattribs=attrs)
    dim.render()


def _compile_text_label(msp: Modelspace, macro: TextLabelMacro) -> None:
    entity = msp.add_text(
        macro.text,
        height=macro.height,
        dxfattribs={"layer": macro.layer, "rotation": macro.rotation_deg},
    )
    entity.set_placement((macro.position.x, macro.position.y))


MACRO_COMPILERS: dict[str, Callable[[Modelspace, Macro], None]] = {
    "room": _compile_room,
    "wall": _compile_wall,
    "door": _compile_door,
    "bolt_circle": _compile_bolt_circle,
    "window": _compile_window,
    "dimension": _compile_dimension,
    "text_label": _compile_text_label,
}


def _add_paperspace_sheet(doc: Drawing, spec: DrawingSpec, msp: Modelspace) -> None:
    psp = doc.layouts.get("Layout1")
    psp.add_lwpolyline([(10, 10), (410, 10), (410, 287), (10, 287)], close=True)
    psp.add_lwpolyline([(285, 10), (410, 10), (410, 52), (285, 52)], close=True)
    psp.add_text(spec.name, height=5.0).set_placement((290, 38))
    psp.add_text(f"UNITS: {spec.units.upper()}", height=3.5).set_placement((290, 27))
    psp.add_text("AUTOCAD AGENT", height=3.0).set_placement((290, 16))
    ext = dxf_bbox.extents(msp)
    if ext.has_data:
        cx = 0.5 * (float(ext.extmin.x) + float(ext.extmax.x))
        cy = 0.5 * (float(ext.extmin.y) + float(ext.extmax.y))
        span = max(float(ext.size.x), float(ext.size.y), 100.0) * 1.25
        psp.add_viewport(
            center=(210, 168),
            size=(380, 215),
            view_center_point=(cx, cy),
            view_height=span,
        )


def compile_spec(spec: DrawingSpec, output_path: Path) -> CompileResult:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = UNIT_MAP[spec.units]
    doc.header["$MEASUREMENT"] = 1 if spec.units in METRIC_UNITS else 0
    _setup_layers(doc, spec)

    msp = doc.modelspace()
    for macro in spec.macros:
        MACRO_COMPILERS[macro.kind](msp, macro)
    _add_paperspace_sheet(doc, spec, msp)

    auditor = doc.audit()
    errors = [str(err) for err in auditor.errors]
    fixes = [str(fix) for fix in auditor.fixes]
    counts = dict(sorted(Counter(entity.dxf.layer for entity in msp).items()))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(output_path)

    return CompileResult(
        output_path=output_path,
        units=spec.units,
        audit_ok=len(errors) == 0,
        errors=errors,
        fixes=fixes,
        entity_counts_by_layer=counts,
    )


def compile_file(spec_path: Path, output_path: Path) -> CompileResult:
    spec = DrawingSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    return compile_spec(spec, output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("spec_path", type=Path)
    parser.add_argument("output_path", type=Path)
    args = parser.parse_args()
    print(compile_file(args.spec_path, args.output_path))

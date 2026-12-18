import sys
from collections import Counter
from math import cos, hypot, radians, sin
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import ezdxf
from ezdxf import bbox as dxf_bbox
from ezdxf.addons.drawing.matplotlib import qsave
from ezdxf.entities import LWPolyline
from pydantic import BaseModel

from schemas.spec import Unit
from src.compiler.dxf_compiler import UNIT_MAP

Point = tuple[float, float]
TOUCH_TOLERANCE = 1e-3


class CritiqueReport(BaseModel):
    passed: bool
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    stats: dict[str, Any]
    preview_path: str


def _issue(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **details}


def _poly_pts(entity: LWPolyline) -> list[Point]:
    return [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]


def _signed_area(pts: list[Point]) -> float:
    if len(pts) < 3:
        return 0.0
    total = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _ensure_ccw(pts: list[Point]) -> list[Point]:
    return list(reversed(pts)) if _signed_area(pts) < 0 else pts


def _inside(p: Point, a: Point, b: Point) -> bool:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9


def _intersect_line(p1: Point, p2: Point, a: Point, b: Point) -> Point:
    dc = (a[0] - b[0], a[1] - b[1])
    dp = (p1[0] - p2[0], p1[1] - p2[1])
    n1 = a[0] * b[1] - a[1] * b[0]
    n2 = p1[0] * p2[1] - p1[1] * p2[0]
    denom = dc[0] * dp[1] - dc[1] * dp[0]
    if abs(denom) < 1e-12:
        return p2
    return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)


def _clip_convex_area(poly_a: list[Point], poly_b: list[Point]) -> float:
    output = _ensure_ccw(poly_a)
    clip = _ensure_ccw(poly_b)
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    output.append(_intersect_line(s, e, a, b))
                output.append(e)
            elif _inside(s, a, b):
                output.append(_intersect_line(s, e, a, b))
            s = e
    return abs(_signed_area(output))


def _axis_rect(pts: list[Point]) -> tuple[float, float, float, float] | None:
    if len(pts) != 4:
        return None
    xs = sorted({round(p[0], 6) for p in pts})
    ys = sorted({round(p[1], 6) for p in pts})
    if len(xs) != 2 or len(ys) != 2:
        return None
    return (xs[0], ys[0], xs[1], ys[1])


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[Point]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _estimate_thickness(pts: list[Point]) -> float:
    if len(pts) < 3:
        return 0.0
    edges = [
        hypot(pts[(i + 1) % len(pts)][0] - pts[i][0], pts[(i + 1) % len(pts)][1] - pts[i][1])
        for i in range(len(pts))
    ]
    return min(edges)


def _extract_structures(
    closed_polys: list[LWPolyline],
) -> tuple[list[list[Point]], list[tuple[list[Point], float, int]]]:
    indexed = [
        (i, _poly_pts(p))
        for i, p in enumerate(closed_polys)
        if len(_poly_pts(p)) >= 3 and p.dxf.layer.upper() not in {"A-WIN", "A-DIM", "A-TEXT"}
    ]
    rects = {i: _axis_rect(pts) for i, pts in indexed}

    paired_inner: set[int] = set()
    paired_outer: set[int] = set()
    room_footprints: list[list[Point]] = []
    wall_items: list[tuple[list[Point], float, int]] = []

    for i, _ in indexed:
        ri = rects[i]
        if ri is None or i in paired_inner or i in paired_outer:
            continue
        ax0, ay0, ax1, ay1 = ri
        for j, _ in indexed:
            if i == j or j in paired_inner or j in paired_outer:
                continue
            rj = rects[j]
            if rj is None:
                continue
            bx0, by0, bx1, by1 = rj
            if bx0 > ax0 and by0 > ay0 and bx1 < ax1 and by1 < ay1:
                gaps = [bx0 - ax0, ax1 - bx1, by0 - ay0, ay1 - by1]
                t = gaps[0]
                if t > 0 and all(abs(g - t) < TOUCH_TOLERANCE for g in gaps):
                    paired_outer.add(i)
                    paired_inner.add(j)
                    room_footprints.append(_rect_poly(ax0, ay0, ax1, ay1))
                    strips = [
                        _rect_poly(ax0, ay0, ax1, ay0 + t),
                        _rect_poly(ax0, ay1 - t, ax1, ay1),
                        _rect_poly(ax0, ay0 + t, ax0 + t, ay1 - t),
                        _rect_poly(ax1 - t, ay0 + t, ax1, ay1 - t),
                    ]
                    for strip in strips:
                        wall_items.append((strip, t, i))
                    break

    for i, pts in indexed:
        if i not in paired_outer and i not in paired_inner:
            wall_items.append((pts, _estimate_thickness(pts), i))

    return room_footprints, wall_items


def _point_strictly_inside_convex(pt: Point, poly: list[Point], margin: float = 1.0) -> bool:
    ccw = _ensure_ccw(poly)
    for i in range(len(ccw)):
        a = ccw[i]
        b = ccw[(i + 1) % len(ccw)]
        edge_len = hypot(b[0] - a[0], b[1] - a[1])
        if edge_len <= 1e-9:
            return False
        cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
        if cross / edge_len <= margin:
            return False
    return True


def _check_overlaps(
    room_footprints: list[list[Point]],
    wall_items: list[tuple[list[Point], float, int]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []

    for a_idx in range(len(room_footprints)):
        for b_idx in range(a_idx + 1, len(room_footprints)):
            overlap = _clip_convex_area(room_footprints[a_idx], room_footprints[b_idx])
            if overlap > TOUCH_TOLERANCE:
                errors.append(
                    _issue(
                        "overlapping_rooms",
                        f"Overlapping rooms detected (area={overlap:.1f})",
                        overlap_area=round(overlap, 3),
                    )
                )

    for a_idx in range(len(wall_items)):
        poly_a, thick_a, group_a = wall_items[a_idx]
        for b_idx in range(a_idx + 1, len(wall_items)):
            poly_b, thick_b, group_b = wall_items[b_idx]
            if group_a == group_b:
                continue
            overlap = _clip_convex_area(poly_a, poly_b)
            junction_allowance = 1.25 * thick_a * thick_b
            if overlap > junction_allowance and overlap > TOUCH_TOLERANCE:
                errors.append(
                    _issue(
                        "overlapping_walls",
                        f"Overlapping walls detected (area={overlap:.1f})",
                        overlap_area=round(overlap, 3),
                    )
                )

    return errors


def _check_door_clearances(
    msp: Any,
    wall_items: list[tuple[list[Point], float, int]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    wall_polys = [poly for poly, _, _ in wall_items]
    if not wall_polys:
        return errors

    for arc in msp.query("ARC"):
        cx, cy = float(arc.dxf.center.x), float(arc.dxf.center.y)
        r = float(arc.dxf.radius)
        start = float(arc.dxf.start_angle)
        end = float(arc.dxf.end_angle)
        span = (end - start) % 360.0
        if span <= 24.0 or r <= 0.0:
            continue
        collided = False
        for step in (0.2, 0.4, 0.5, 0.6, 0.8):
            theta = radians(start + step * span)
            for rf in (0.5, 0.85):
                px = cx + rf * r * cos(theta)
                py = cy + rf * r * sin(theta)
                if any(_point_strictly_inside_convex((px, py), w) for w in wall_polys):
                    collided = True
                    break
            if collided:
                break
        if collided:
            errors.append(
                _issue(
                    "door_swing_collision",
                    f"Door swing on layer '{arc.dxf.layer}' collides with a wall",
                    layer=arc.dxf.layer,
                )
            )
    return errors


def lint_dxf(
    dxf_path: Path,
    preview_path: Path | None = None,
    expected_units: Unit | None = None,
    max_extent: float = 100_000.0,
) -> CritiqueReport:
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if doc.units == 0:
        errors.append(_issue("missing_units", "Missing drawing units ($INSUNITS is 0)"))
    elif expected_units is not None and doc.units != UNIT_MAP[expected_units]:
        errors.append(
            _issue(
                "mismatched_units",
                f"Mismatched units: expected {expected_units} ({UNIT_MAP[expected_units]}), got {doc.units}",
                expected=UNIT_MAP[expected_units],
                actual=doc.units,
            )
        )

    entity_counts = dict(sorted(Counter(e.dxf.layer for e in msp).items()))
    defined_layers = [
        layer.dxf.name
        for layer in doc.layers
        if layer.dxf.name.lower() not in {"0", "defpoints"}
    ]
    for layer_name in defined_layers:
        if entity_counts.get(layer_name, 0) == 0:
            warnings.append(_issue("empty_layer", f"Empty layer: '{layer_name}'", layer=layer_name))

    total_entities = len(msp)
    if total_entities == 0:
        errors.append(_issue("empty_modelspace", "Modelspace contains no entities"))

    closed_polys: list[LWPolyline] = []
    for entity in msp:
        dxftype = entity.dxftype()
        if dxftype == "LWPOLYLINE":
            if not entity.closed:
                errors.append(
                    _issue(
                        "open_polyline",
                        f"Open polyline on layer '{entity.dxf.layer}' ({len(entity)} vertices)",
                        layer=entity.dxf.layer,
                    )
                )
            else:
                closed_polys.append(entity)
        elif dxftype == "POLYLINE" and not entity.is_closed:
            errors.append(
                _issue(
                    "open_polyline",
                    f"Open polyline on layer '{entity.dxf.layer}'",
                    layer=entity.dxf.layer,
                )
            )

    bbox_dict: dict[str, float] | None = None
    ext = dxf_bbox.extents(msp)
    if ext.has_data:
        min_x, min_y = float(ext.extmin.x), float(ext.extmin.y)
        max_x, max_y = float(ext.extmax.x), float(ext.extmax.y)
        width = max_x - min_x
        height = max_y - min_y
        bbox_dict = {
            "min_x": min_x,
            "min_y": min_y,
            "max_x": max_x,
            "max_y": max_y,
            "width": width,
            "height": height,
        }
        if width <= 0 or height <= 0:
            errors.append(
                _issue("degenerate_bbox", "Degenerate drawing bounding box (zero width or height)")
            )
        if max(abs(min_x), abs(min_y), abs(max_x), abs(max_y)) > max_extent:
            errors.append(
                _issue("out_of_bounds", f"Drawing extents exceed max_extent ({max_extent})")
            )

    room_footprints, wall_items = _extract_structures(closed_polys)
    errors.extend(_check_overlaps(room_footprints, wall_items))
    errors.extend(_check_door_clearances(msp, wall_items))

    target_preview = preview_path if preview_path is not None else dxf_path.with_suffix(".png")
    target_preview.parent.mkdir(parents=True, exist_ok=True)
    if total_entities > 0:
        qsave(msp, target_preview, bg="#111111", dpi=150)

    stats: dict[str, Any] = {
        "units": doc.units,
        "entity_count": total_entities,
        "layers_defined": defined_layers,
        "layers_used": entity_counts,
        "bbox": bbox_dict,
    }

    return CritiqueReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        stats=stats,
        preview_path=str(target_preview),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dxf_path", type=Path)
    parser.add_argument("--units", default=None)
    args = parser.parse_args()
    print(lint_dxf(args.dxf_path, expected_units=args.units).model_dump_json())

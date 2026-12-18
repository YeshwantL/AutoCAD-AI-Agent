import unittest
from pathlib import Path

from schemas.spec import DrawingSpec
from src.compiler import compile_file, compile_spec
from src.critic import lint_dxf


class TestCriticLinter(unittest.TestCase):
    def test_clean_fixture_passes(self) -> None:
        dxf_path = Path("out/sample_spec.dxf")
        compile_file(Path("tests/sample_spec.json"), dxf_path)
        report = lint_dxf(dxf_path, expected_units="mm")
        self.assertTrue(report.passed, report.errors)
        self.assertEqual(report.errors, [])
        png = Path(report.preview_path)
        self.assertTrue(png.exists() and png.stat().st_size > 0)

    def test_flawed_overlap_fixture_fails(self) -> None:
        dxf_path = Path("out/flawed_spec.dxf")
        compile_file(Path("tests/flawed_spec.json"), dxf_path)
        report = lint_dxf(dxf_path, expected_units="mm")
        self.assertFalse(report.passed)
        self.assertTrue(any(err["code"] == "overlapping_rooms" for err in report.errors))
        png = Path(report.preview_path)
        self.assertTrue(png.exists() and png.stat().st_size > 0)

    def test_window_dimension_text_macros_pass(self) -> None:
        spec = DrawingSpec.model_validate(
            {
                "name": "annotated_room",
                "units": "mm",
                "layers": [
                    {"name": "A-WALL"},
                    {"name": "A-WIN"},
                    {"name": "A-DIM"},
                    {"name": "A-TEXT"},
                ],
                "macros": [
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 0, "y": 0},
                        "width": 4000,
                        "height": 3000,
                        "wall_thickness": 200,
                    },
                    {
                        "kind": "window",
                        "origin": {"x": 1200, "y": 100},
                        "width": 1500,
                        "depth": 180,
                    },
                    {
                        "kind": "dimension",
                        "p1": {"x": 0, "y": 0},
                        "p2": {"x": 4000, "y": 0},
                        "offset": -400,
                        "mode": "aligned",
                    },
                    {
                        "kind": "dimension",
                        "p1": {"x": 0, "y": 0},
                        "p2": {"x": 0, "y": 3000},
                        "offset": 400,
                        "mode": "linear",
                        "angle_deg": 90,
                    },
                    {
                        "kind": "text_label",
                        "position": {"x": 1500, "y": 1500},
                        "text": "STUDIO",
                        "height": 180,
                    },
                ],
            }
        )
        dxf_path = Path("out/annotated_room.dxf")
        res = compile_spec(spec, dxf_path)
        self.assertTrue(res.audit_ok, res.errors)
        self.assertEqual(res.entity_counts_by_layer["A-WIN"], 5)
        self.assertEqual(res.entity_counts_by_layer["A-DIM"], 2)
        self.assertEqual(res.entity_counts_by_layer["A-TEXT"], 1)
        report = lint_dxf(dxf_path, expected_units="mm")
        self.assertTrue(report.passed, report.errors)
        png = Path(report.preview_path)
        self.assertTrue(png.exists() and png.stat().st_size > 0)

    def test_door_swing_collision_fails(self) -> None:
        spec = DrawingSpec.model_validate(
            {
                "name": "door_collision",
                "units": "mm",
                "layers": [{"name": "A-WALL"}, {"name": "A-DOOR"}],
                "macros": [
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 0, "y": 0},
                        "width": 4000,
                        "height": 3000,
                        "wall_thickness": 200,
                    },
                    {
                        "kind": "wall",
                        "layer": "A-WALL",
                        "start": {"x": 2000, "y": 0},
                        "end": {"x": 2000, "y": 3000},
                        "thickness": 200,
                    },
                    {
                        "kind": "door",
                        "layer": "A-DOOR",
                        "hinge": {"x": 1500, "y": 1500},
                        "width": 900,
                        "angle_deg": 0,
                        "swing": "ccw",
                    },
                ],
            }
        )
        dxf_path = Path("out/door_collision.dxf")
        compile_spec(spec, dxf_path)
        report = lint_dxf(dxf_path, expected_units="mm")
        self.assertFalse(report.passed)
        self.assertTrue(any(err["code"] == "door_swing_collision" for err in report.errors))


if __name__ == "__main__":
    unittest.main()

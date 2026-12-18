from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, ConfigDict, Field

from schemas.spec import Unit

DEFAULT_STANDARDS_PATH = ROOT / "standards" / "layers.json"


class LayerStyle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color: int = Field(default=7, ge=1, le=255)
    linetype: str = Field(default="CONTINUOUS", min_length=1, max_length=32)
    lineweight: int = Field(default=25, ge=-3, le=211)


class UnitDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wall_thickness: float = Field(gt=0)
    door_width: float = Field(gt=0)
    door_clearance: float = Field(gt=0)
    bolt_circle_margin: float = Field(gt=0)


class StandardsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: dict[str, LayerStyle]
    defaults: dict[Unit, UnitDefaults]


@lru_cache(maxsize=4)
def _load_cached(path: Path) -> StandardsConfig:
    return StandardsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def load_standards(path: Path | None = None) -> StandardsConfig:
    target = (path or DEFAULT_STANDARDS_PATH).resolve()
    return _load_cached(target)


def get_layer_style(layer_name: str, path: Path | None = None) -> LayerStyle:
    standards = load_standards(path)
    return standards.layers.get(layer_name, LayerStyle(color=7, linetype="CONTINUOUS", lineweight=25))


def get_unit_defaults(units: Unit, path: Path | None = None) -> UnitDefaults:
    standards = load_standards(path)
    return standards.defaults[units]

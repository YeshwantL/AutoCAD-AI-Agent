from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Unit = Literal["mm", "cm", "m", "in"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point2D(StrictModel):
    x: float = Field(ge=-1_000_000, le=1_000_000)
    y: float = Field(ge=-1_000_000, le=1_000_000)


class LayerDef(StrictModel):
    name: str = Field(min_length=1, max_length=64)
    color: int = Field(default=7, ge=1, le=255)
    linetype: str = Field(default="CONTINUOUS", min_length=1, max_length=32)


class RoomMacro(StrictModel):
    kind: Literal["room"] = "room"
    layer: str = Field(min_length=1, max_length=64)
    origin: Point2D
    width: float = Field(gt=0, le=500_000)
    height: float = Field(gt=0, le=500_000)
    wall_thickness: float = Field(default=150.0, gt=0, le=5_000)


class WallMacro(StrictModel):
    kind: Literal["wall"] = "wall"
    layer: str = Field(min_length=1, max_length=64)
    start: Point2D
    end: Point2D
    thickness: float = Field(default=150.0, gt=0, le=5_000)

    @model_validator(mode="after")
    def validate_non_zero_length(self) -> "WallMacro":
        if self.start.x == self.end.x and self.start.y == self.end.y:
            raise ValueError("wall start and end must differ")
        return self


class DoorMacro(StrictModel):
    kind: Literal["door"] = "door"
    layer: str = Field(min_length=1, max_length=64)
    hinge: Point2D
    width: float = Field(gt=0, le=10_000)
    angle_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    swing: Literal["cw", "ccw"] = "ccw"


class BoltCircleMacro(StrictModel):
    kind: Literal["bolt_circle"] = "bolt_circle"
    layer: str = Field(min_length=1, max_length=64)
    center: Point2D
    pcd: float = Field(gt=0, le=100_000)
    bolt_count: int = Field(ge=3, le=64)
    hole_diameter: float = Field(gt=0, le=10_000)
    start_angle_deg: float = Field(default=0.0, ge=0.0, lt=360.0)

    @model_validator(mode="after")
    def validate_hole_fits_pcd(self) -> "BoltCircleMacro":
        if self.hole_diameter >= self.pcd:
            raise ValueError("hole_diameter must be smaller than pcd")
        return self


class WindowMacro(StrictModel):
    kind: Literal["window"] = "window"
    layer: str = Field(default="A-WIN", min_length=1, max_length=64)
    origin: Point2D
    width: float = Field(gt=0, le=20_000)
    depth: float = Field(default=150.0, gt=0, le=5_000)
    angle_deg: float = Field(default=0.0, ge=0.0, lt=360.0)


class DimensionMacro(StrictModel):
    kind: Literal["dimension"] = "dimension"
    layer: str = Field(default="A-DIM", min_length=1, max_length=64)
    p1: Point2D
    p2: Point2D
    offset: float = Field(default=300.0, ge=-50_000, le=50_000)
    mode: Literal["aligned", "linear"] = "aligned"
    angle_deg: float = Field(default=0.0, ge=0.0, lt=360.0)

    @model_validator(mode="after")
    def validate_non_zero_span(self) -> "DimensionMacro":
        if self.p1.x == self.p2.x and self.p1.y == self.p2.y:
            raise ValueError("dimension p1 and p2 must differ")
        return self


class TextLabelMacro(StrictModel):
    kind: Literal["text_label"] = "text_label"
    layer: str = Field(default="A-TEXT", min_length=1, max_length=64)
    position: Point2D
    text: str = Field(min_length=1, max_length=256)
    height: float = Field(default=150.0, gt=0, le=5_000)
    rotation_deg: float = Field(default=0.0, ge=0.0, lt=360.0)


Macro = Annotated[
    RoomMacro
    | WallMacro
    | DoorMacro
    | BoltCircleMacro
    | WindowMacro
    | DimensionMacro
    | TextLabelMacro,
    Field(discriminator="kind"),
]


class DrawingSpec(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    units: Unit = "mm"
    assumptions: list[str] = Field(default_factory=list, max_length=32)
    layers: list[LayerDef] = Field(min_length=1, max_length=64)
    macros: list[Macro] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_layers_and_refs(self) -> "DrawingSpec":
        layer_names = [layer.name for layer in self.layers]
        if len(layer_names) != len(set(layer_names)):
            raise ValueError("layer names must be unique")
        known = set(layer_names)
        for macro in self.macros:
            if macro.layer not in known:
                raise ValueError(f"unknown layer '{macro.layer}'")
        return self

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from schemas.spec import DrawingSpec

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _default_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if key:
        return key
    return "local" if os.environ.get("OPENAI_BASE_URL") else ""


def _extract_json(text: str) -> str:
    stripped = text.strip()
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


@dataclass
class TokenUsage:
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, prompt_tokens: int = 0, completion_tokens: int = 0, total_tokens: int = 0) -> None:
        self.steps += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += total_tokens or (prompt_tokens + completion_tokens)

    def to_dict(self) -> dict[str, int]:
        return {
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class LLMClient(Protocol):
    def plan(self, prompt: str, usage: TokenUsage) -> DrawingSpec: ...

    def patch(
        self, spec_json: str, errors: list[dict[str, Any]], usage: TokenUsage
    ) -> DrawingSpec: ...


class MockLLMClient:
    def plan(self, prompt: str, usage: TokenUsage) -> DrawingSpec:
        usage.add(prompt_tokens=140, completion_tokens=240)
        return DrawingSpec.model_validate(
            {
                "name": "mock_2bed_balcony",
                "units": "mm",
                "assumptions": [
                    f"Interpreted '{prompt}' in metric millimeters (mm)",
                    "Placed two 3600x3200 mm bedrooms and a 3600x1500 mm balcony zone",
                    "Used 200 mm walls on A-WALL and 900 mm swing doors on A-DOOR",
                ],
                "layers": [
                    {"name": "A-WALL", "color": 7, "linetype": "CONTINUOUS"},
                    {"name": "A-DOOR", "color": 3, "linetype": "CONTINUOUS"},
                ],
                "macros": [
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 0, "y": 0},
                        "width": 3600,
                        "height": 3200,
                        "wall_thickness": 200,
                    },
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 2400, "y": 0},
                        "width": 3600,
                        "height": 3200,
                        "wall_thickness": 200,
                    },
                    {
                        "kind": "room",
                        "layer": "A-WALL",
                        "origin": {"x": 0, "y": 3300},
                        "width": 3600,
                        "height": 1500,
                        "wall_thickness": 150,
                    },
                    {
                        "kind": "door",
                        "layer": "A-DOOR",
                        "hinge": {"x": 1400, "y": 3200},
                        "width": 900,
                        "angle_deg": 0,
                        "swing": "ccw",
                    },
                ],
            }
        )

    def patch(
        self, spec_json: str, errors: list[dict[str, Any]], usage: TokenUsage
    ) -> DrawingSpec:
        usage.add(prompt_tokens=165, completion_tokens=190)
        data = json.loads(spec_json)
        if any(err.get("code") == "overlapping_rooms" for err in errors):
            cursor_x = 0.0
            for macro in data.get("macros", []):
                if macro.get("kind") == "room" and float(macro["origin"]["y"]) == 0.0:
                    macro["origin"]["x"] = cursor_x
                    cursor_x += float(macro["width"]) + 100.0
        return DrawingSpec.model_validate(data)


@dataclass
class OpenAICompatClient:
    model: str = field(
        default_factory=lambda: os.environ.get("OPENAI_MODEL")
        or os.environ.get("CAD_AGENT_MODEL", "gpt-4o-mini")
    )
    api_key: str = field(default_factory=_default_api_key)
    base_url: str = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    )
    timeout: float = field(
        default_factory=lambda: float(os.environ.get("OPENAI_TIMEOUT", "120"))
    )

    def __post_init__(self) -> None:
        if not self.api_key and self.base_url.rstrip("/") != DEFAULT_OPENAI_BASE_URL:
            self.api_key = "local"

    def _post_chat(
        self,
        system: str,
        user: str,
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        body_dict: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if response_format is not None:
            body_dict["response_format"] = response_format
        payload = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _chat_json(
        self,
        system: str,
        user: str,
        usage: TokenUsage,
        schema: dict[str, Any] | None = None,
    ) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required when not using --mock")

        formats: list[dict[str, Any] | None] = []
        if schema is not None:
            formats.append(
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "DrawingSpec",
                        "schema": schema,
                        "strict": True,
                    },
                }
            )
        formats.extend([{"type": "json_object"}, None])

        body: dict[str, Any] | None = None
        last_err: Exception | None = None
        for fmt in formats:
            try:
                body = self._post_chat(system, user, fmt)
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 404, 422):
                    last_err = exc
                    continue
                raise
        if body is None:
            assert last_err is not None
            raise last_err

        u = body.get("usage", {})
        usage.add(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
            total_tokens=int(u.get("total_tokens", 0)),
        )
        return _extract_json(body["choices"][0]["message"]["content"])

    def plan(self, prompt: str, usage: TokenUsage) -> DrawingSpec:
        schema = DrawingSpec.model_json_schema()
        system = (
            "Expand the user's CAD request into a valid DrawingSpec JSON with explicit assumptions. "
            "Never output DXF or AutoLISP. Return JSON only matching schema: " + json.dumps(schema)
        )
        raw = self._chat_json(system, prompt, usage, schema=schema)
        return DrawingSpec.model_validate_json(raw)

    def patch(
        self, spec_json: str, errors: list[dict[str, Any]], usage: TokenUsage
    ) -> DrawingSpec:
        schema = DrawingSpec.model_json_schema()
        system = (
            "You are a stateless CAD geometry patcher. Given ONLY the current DrawingSpec JSON "
            "and critic errors, output a repaired DrawingSpec JSON only matching schema: "
            + json.dumps(schema)
        )
        user = json.dumps({"current_spec": json.loads(spec_json), "critic_errors": errors})
        raw = self._chat_json(system, user, usage, schema=schema)
        return DrawingSpec.model_validate_json(raw)

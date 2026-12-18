import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.llm import OpenAICompatClient, TokenUsage


def main() -> int:
    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY") or "local"
    timeout = float(os.environ.get("OPENAI_TIMEOUT", "120"))
    model = os.environ.get("OPENAI_MODEL") or os.environ.get("CAD_AGENT_MODEL", "")

    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            models_body = json.loads(resp.read().decode("utf-8"))
        models = [m.get("id", "") for m in models_body.get("data", [])]
        if not model and models:
            model = models[0]
        models_ms = (time.perf_counter() - t0) * 1000.0
        print(f"MODELS_OK ({models_ms:.0f} ms): {models}")
    except Exception as exc:
        print(f"FAIL (/models): {exc}")
        return 1

    if not model:
        print("FAIL: set OPENAI_MODEL or serve at least one model")
        return 1

    client = OpenAICompatClient(model=model, api_key=api_key, base_url=base_url, timeout=timeout)
    usage = TokenUsage()
    t1 = time.perf_counter()
    try:
        raw = client._chat_json(
            'Return ONLY valid JSON: {"ok": true, "echo": "pong"}',
            "ping",
            usage,
        )
        parsed = json.loads(raw)
        chat_ms = (time.perf_counter() - t1) * 1000.0
        passed = isinstance(parsed, dict) and parsed.get("ok") is True
        print(
            f"{'PASS' if passed else 'FAIL'} ({chat_ms:.0f} ms) model={model} response={parsed} tokens={usage.total_tokens}"
        )
        return 0 if passed else 1
    except Exception as exc:
        chat_ms = (time.perf_counter() - t1) * 1000.0
        print(f"FAIL ({chat_ms:.0f} ms) model={model}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import MockLLMClient, OpenAICompatClient, run_agent
from src.bridge import AutoCADScriptBridge, ODAConverterBridge


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoCAD Agentic AI MVP CLI")
    parser.add_argument("prompt", help="Casual CAD drawing prompt")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--bridge", choices=["none", "oda", "scr", "all"], default="none")
    args = parser.parse_args()

    if args.mock:
        client = MockLLMClient()
    else:
        client = OpenAICompatClient(model=args.model) if args.model else OpenAICompatClient()

    report = run_agent(prompt=args.prompt, out_dir=args.out_dir, client=client)
    output = report.model_dump()

    if args.bridge != "none":
        dxf_path = Path(report.dxf_path)
        bridge_dir = args.out_dir / "bridge"
        bridges = {}
        if args.bridge in {"oda", "all"}:
            bridges["oda"] = ODAConverterBridge(dry_run=args.mock).execute(dxf_path, bridge_dir).model_dump()
        if args.bridge in {"scr", "all"}:
            bridges["scr"] = AutoCADScriptBridge().execute(dxf_path, bridge_dir).model_dump()
        output["bridge"] = bridges

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

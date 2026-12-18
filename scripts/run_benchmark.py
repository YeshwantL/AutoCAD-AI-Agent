import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import MockLLMClient, OpenAICompatClient, run_agent, run_phased_agent


def load_prompts(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_suite(
    prompts_path: Path,
    out_file: Path,
    runs_dir: Path,
    live: bool = False,
    phased: bool = False,
) -> tuple[dict[str, Any], bool]:
    prompts = load_prompts(prompts_path)
    client = OpenAICompatClient() if live else MockLLMClient()
    results: list[dict[str, Any]] = []
    missing_artifacts = False

    for idx, prompt in enumerate(prompts, start=1):
        case_dir = runs_dir / f"case_{idx:02d}"
        if phased:
            report = run_phased_agent(prompt=prompt, out_dir=case_dir, client=client)
        else:
            report = run_agent(prompt=prompt, out_dir=case_dir, client=client)
        dxf_path = Path(report.dxf_path)
        png_path = Path(report.preview_path)
        report_path = case_dir / "report.json"

        artifacts_ok = (
            dxf_path.is_file()
            and dxf_path.stat().st_size > 0
            and png_path.is_file()
            and png_path.stat().st_size > 0
            and report_path.is_file()
            and report_path.stat().st_size > 0
        )
        if not artifacts_ok:
            missing_artifacts = True

        entry: dict[str, Any] = {
            "index": idx,
            "prompt": prompt,
            "passed": report.passed,
            "attempts": report.attempts,
            "errors": report.errors,
            "dxf_path": str(dxf_path),
            "png_path": str(png_path),
            "report_path": str(report_path),
        }
        if phased:
            entry["phases_completed"] = report.phases_completed
            entry["blocked_at_phase"] = report.blocked_at_phase
        results.append(entry)

    summary = {
        "mode": "live" if live else "mock",
        "phased": phased,
        "total": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "results": results,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, not missing_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoCAD Agent Benchmark Runner")
    parser.add_argument("--prompts", type=Path, default=Path("tests/prompts.txt"))
    parser.add_argument("--out", type=Path, default=Path("out/benchmark.json"))
    parser.add_argument("--runs-dir", type=Path, default=Path("out/benchmark"))
    parser.add_argument("--phased", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mock", action="store_true")
    group.add_argument("--live", action="store_true")
    args = parser.parse_args()

    summary, ok = run_suite(
        prompts_path=args.prompts,
        out_file=args.out,
        runs_dir=args.runs_dir,
        live=args.live,
        phased=args.phased,
    )
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

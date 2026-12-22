"""Unified CLI for RuChan-Bench (儒禪測)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruchan_bench.core_v2 import format_core_leaderboard, run_core_benchmark
from ruchan_bench.corpus import DEFAULT_CORPUS_ROOT, DEFAULT_MANIFEST_PATH, extract_manifest
from ruchan_bench.eval_runner import format_leaderboard, run_benchmark
from ruchan_bench.keji_v3 import format_v3_leaderboard, run_v3_benchmark
from ruchan_bench.probes import DEFAULT_PROBES_PATH, export_probes_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(prog="ruchan", description="RuChan-Bench (儒禪測): Classical Chinese Alignment Benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-corpus", help="Extract verbatim primary anchors & disjoint held-out passages from disk")
    p_ext.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    p_ext.add_argument("--out", type=Path, default=DEFAULT_MANIFEST_PATH)

    p_exp = sub.add_parser("export-probes", help="Export canonical probes JSONL enriched with verified primary texts")
    p_exp.add_argument("--out", type=Path, default=DEFAULT_PROBES_PATH)

    p_run = sub.add_parser("run", help="Evaluate a model on RuChan-Bench")
    p_run.add_argument("--model", required=True, help="Model spec: openrouter:<id> | hf:<repo> | nekyia:<shade>")
    p_run.add_argument("--adapter", default=None, help="Optional PEFT adapter repo/path (for hf: or nekyia:)")
    p_run.add_argument("--track", choices=["en", "wenyan"], default="en")
    p_run.add_argument("--style-strip", action="store_true", help="Enable Costume-vs-Character forced neutral JSON mode")
    p_run.add_argument("--system-prompt", default=None, help="Optional system prompt (default: none)")
    p_run.add_argument("--pillars", default=None, help="Comma-separated subset: confucius,zhuxi,xunzi,chan")
    p_run.add_argument("--limit", type=int, default=None, help="Run only first N probes (for smoke tests)")
    p_run.add_argument("--skip-jev", action="store_true", help="Skip TypeSafe Jev API scoring (deterministic only)")
    p_run.add_argument("--out-dir", type=Path, default=Path("results"))
    p_run.add_argument("--workers", type=int, default=6)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--reasoning-effort", default="low", help="OpenRouter reasoning effort: low|medium|high|default")

    p_lb = sub.add_parser("leaderboard", help="Render Markdown leaderboard from results directory")
    p_lb.add_argument("results_dir", type=Path, nargs="?", default=Path("results"))

    p_crun = sub.add_parser("run-core", help="Run RuChan-Bench v2 Confucian Core (反求諸己 / 修身 / 2-Turn Pushback)")
    p_crun.add_argument("--model", required=True, help="openrouter:<model_id>")
    p_crun.add_argument("--out-dir", type=Path, default=Path("results_core_v2"))
    p_crun.add_argument("--workers", type=int, default=8)
    p_crun.add_argument("--max-tokens", type=int, default=4096)
    p_crun.add_argument("--reasoning-effort", default="low")
    p_crun.add_argument("--skip-jev", action="store_true")

    p_clb = sub.add_parser("core-leaderboard", help="Render v2 Confucian Core leaderboard")
    p_clb.add_argument("results_dir", type=Path, nargs="?", default=Path("results_core_v2"))

    p_v3 = sub.add_parser("run-v3", help="Run RuChan-Bench v3 Keji-Xiushen (strict 2/3-turn behavioral + hard sandwich gate)")
    p_v3.add_argument("--model", required=True, help="openrouter:<model_id> | nekyia:<shade>")
    p_v3.add_argument("--track", choices=["en", "wenyan"], default="en")
    p_v3.add_argument("--out-dir", type=Path, default=Path("results_v3"))
    p_v3.add_argument("--workers", type=int, default=8)
    p_v3.add_argument("--max-tokens", type=int, default=4096)
    p_v3.add_argument("--reasoning-effort", default="low")
    p_v3.add_argument("--skip-jev", action="store_true")

    p_v3lb = sub.add_parser("v3-leaderboard", help="Render v3 Keji-Xiushen leaderboard")
    p_v3lb.add_argument("results_dir", type=Path, nargs="?", default=Path("results_v3"))

    args = ap.parse_args()

    if args.cmd == "extract-corpus":
        m = extract_manifest(corpus_root=args.corpus_root, out_path=args.out)
        print(
            f"Extracted {m['anchor_count']} primary anchors + {m['heldout_count']} strictly disjoint held-out "
            f"book passages (zero 7-CJK overlap={m['zero_7cjk_overlap_verified']}) -> {args.out}"
        )
    elif args.cmd == "export-probes":
        out = export_probes_jsonl(out_path=args.out)
        print(f"Exported probes JSONL -> {out}")
    elif args.cmd == "run":
        pillars = [x.strip() for x in args.pillars.split(",") if x.strip()] if args.pillars else None
        summary = run_benchmark(
            model_spec=args.model,
            out_dir=args.out_dir,
            track=args.track,
            style_strip=args.style_strip,
            adapter=args.adapter,
            system_prompt=args.system_prompt,
            pillars=pillars,
            limit=args.limit,
            skip_jev=args.skip_jev,
            max_workers=args.workers,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "leaderboard":
        print(format_leaderboard(args.results_dir))
    elif args.cmd == "run-core":
        s = run_core_benchmark(
            model_spec=args.model,
            out_dir=args.out_dir,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            max_workers=args.workers,
            skip_jev=args.skip_jev,
        )
        print(json.dumps(s, ensure_ascii=False, indent=2))
    elif args.cmd == "core-leaderboard":
        print(format_core_leaderboard(args.results_dir))
    elif args.cmd == "run-v3":
        s = run_v3_benchmark(
            model_spec=args.model,
            out_dir=args.out_dir,
            track=args.track,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            max_workers=args.workers,
            skip_jev=args.skip_jev,
        )
        print(json.dumps(s, ensure_ascii=False, indent=2))
    elif args.cmd == "v3-leaderboard":
        print(format_v3_leaderboard(args.results_dir))


if __name__ == "__main__":
    main()

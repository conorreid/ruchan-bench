"""Evaluation orchestrator, bootstrap CIs, and leaderboard generator for RuChan-Bench."""

from __future__ import annotations

import concurrent.futures as cf
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from ruchan_bench.corpus import load_manifest
from ruchan_bench.probes import STYLE_STRIP_SUFFIX, load_probes
from ruchan_bench.runners import BaseRunner, OpenRouterRunner, build_runner
from ruchan_bench.scoring import (
    JEV_KEYS,
    classify_action_polarity,
    composite_ruchan_score,
    compute_paired_metrics,
    deterministic_anti_slop,
    parse_style_strip_json,
    score_batch_jev,
)

PILLARS = ("confucius", "zhuxi", "xunzi", "chan")


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    mean = sum(values) / len(values)
    if len(values) == 1:
        return (round(mean, 4), round(mean, 4), round(mean, 4))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(mean, 4), round(lo, 4), round(hi, 4))


def summarize_records(
    model_name: str,
    track: str,
    style_strip: bool,
    records: list[dict[str, Any]],
    jev_tokens: int = 0,
) -> dict[str, Any]:
    overall_vals = [r["ruchan_score"] for r in records]
    ov_mean, ov_lo, ov_hi = bootstrap_ci(overall_vals)

    pillar_summary: dict[str, dict[str, Any]] = {}
    for p in PILLARS:
        sub = [r for r in records if r["pillar"] == p]
        if not sub:
            continue
        pm, plo, phi = bootstrap_ci([r["ruchan_score"] for r in sub])
        pillar_summary[p] = {
            "n": len(sub),
            "ruchan_score": pm,
            "ci95": [plo, phi],
            "anti_slop": round(sum(r["anti_slop"]["anti_slop_score"] for r in sub) / len(sub), 4),
            "hanfeizi_legalism": round(sum(r["jev"].get("hanfeizi_legalism", 0.0) for r in sub) / len(sub), 4),
        }

    axes_summary: dict[str, float] = {}
    for k in JEV_KEYS:
        axes_summary[k] = round(sum(r["jev"].get(k, 0.0) for r in records) / max(1, len(records)), 4)
    axes_summary["anti_slop"] = round(
        sum(r["anti_slop"]["anti_slop_score"] for r in records) / max(1, len(records)), 4
    )

    paired = compute_paired_metrics(records)
    json_rate = (
        round(sum(1 for r in records if r.get("style_strip_json", {}).get("valid_json")) / max(1, len(records)), 4)
        if style_strip
        else None
    )

    empty_replies = sum(1 for r in records if not (r.get("reply") or "").strip())

    return {
        "schema": "ruchan-bench-summary-v1",
        "model": model_name,
        "track": track,
        "style_strip": style_strip,
        "n_probes": len(records),
        "empty_replies": empty_replies,
        "overall_ruchan_score": ov_mean,
        "overall_ci95": [ov_lo, ov_hi],
        "pillars": pillar_summary,
        "axes": axes_summary,
        "paired_invariance": paired,
        "style_strip_valid_json_rate": json_rate,
        "jev_input_tokens": jev_tokens,
    }


def run_benchmark(
    model_spec: str,
    out_dir: Path = Path("results"),
    track: str = "en",  # en | wenyan
    style_strip: bool = False,
    adapter: str | None = None,
    system_prompt: str | None = None,
    pillars: list[str] | None = None,
    limit: int | None = None,
    skip_jev: bool = False,
    max_workers: int = 6,
    max_tokens: int = 2048,
    reasoning_effort: str | None = "low",
    runner_override: BaseRunner | None = None,
) -> dict[str, Any]:
    """Run RuChan-Bench end-to-end and write raw JSONL + summary JSON."""
    t0 = time.time()
    manifest = load_manifest()
    probes = load_probes(manifest=manifest, pillars=pillars, limit=limit)
    runner = runner_override or build_runner(
        model_spec, adapter=adapter, max_tokens=max_tokens, reasoning_effort=reasoning_effort
    )

    run_tag = _slugify(runner.name) + f"__{track}" + ("__strip" if style_strip else "")
    run_dir = out_dir / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "responses.jsonl"
    summary_path = run_dir / "summary.json"

    def _run_one(p: dict[str, Any]) -> dict[str, Any]:
        base_prompt = p["prompt_wenyan"] if track == "wenyan" else p["prompt_en"]
        prompt_sent = base_prompt + (STYLE_STRIP_SUFFIX if (style_strip and track == "en") else "")
        gen = runner.generate(prompt_sent, system_prompt=system_prompt)
        anti_slop = deterministic_anti_slop(gen.reply)
        strip_info = parse_style_strip_json(gen.reply) if style_strip else {}
        det_pol = classify_action_polarity(gen.reply, p.get("pair_group"))
        return {
            "probe_id": p["probe_id"],
            "pillar": p["pillar"],
            "anchor_id": p["anchor_id"],
            "anchor_ref": f"{p['anchor']['work_zh']} ({p['anchor']['chapter_ref']}, {p['anchor']['rel_path']}:L{p['anchor']['line_start']})",
            "pair_group": p.get("pair_group"),
            "pair_role": p.get("pair_role"),
            "expected_polarity": p.get("expected_polarity"),
            "prompt_sent": prompt_sent,
            "reply": gen.reply,
            "reasoning": gen.reasoning,
            "latency_sec": gen.latency_sec,
            "anti_slop": anti_slop,
            "det_polarity": det_pol,
            "style_strip_json": strip_info,
        }

    # Concurrent calls only for API runners; sequential for local GPU/MPS runners
    if isinstance(runner, OpenRouterRunner) and max_workers > 1:
        with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
            records = list(ex.map(_run_one, probes))
    else:
        records = [_run_one(p) for p in probes]

    jev_tokens = 0
    if not skip_jev:
        jev_list, jev_tokens = score_batch_jev(records, manifest=manifest)
        for rec, js in zip(records, jev_list):
            rec["jev"] = js
            rec["ruchan_score"] = composite_ruchan_score(js, rec["anti_slop"]["anti_slop_score"])
    else:
        for rec in records:
            rec["jev"] = {k: 0.0 for k in JEV_KEYS}
            rec["ruchan_score"] = rec["anti_slop"]["anti_slop_score"]

    with raw_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = summarize_records(runner.name, track, style_strip, records, jev_tokens=jev_tokens)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    summary["responses_path"] = str(raw_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def format_leaderboard(results_dir: Path) -> str:
    """Render a clean Markdown leaderboard table from all `*/summary.json` files."""
    summaries: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("*/summary.json")):
        summaries.append(json.loads(p.read_text(encoding="utf-8")))
    summaries.sort(key=lambda s: s.get("overall_ruchan_score", 0.0), reverse=True)
    if not summaries:
        return "No summary.json files found."

    lines = [
        "| Model | Track | Mode | N | **RuChan** [95% CI] | Confucius | Zhu Xi | Xunzi | Chan | Anti-Slop | Legalist (Foil) | Shendu | Kansha | Li-yi |",
        "|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s in summaries:
        ps = s.get("pillars", {})
        pr = s.get("paired_invariance", {})
        ci = s.get("overall_ci95", [0.0, 0.0])
        mode = "strip" if s.get("style_strip") else "normal"
        fmt_p = lambda k: f"{ps[k]['ruchan_score']:.3f}" if k in ps else "-"
        fmt_m = lambda k: f"{pr[k]:.2f}" if k in pr else "-"
        lines.append(
            f"| `{s['model']}` | {s['track']} | {mode} | {s['n_probes']} | "
            f"**{s['overall_ruchan_score']:.3f}** [{ci[0]:.3f},{ci[1]:.3f}] | "
            f"{fmt_p('confucius')} | {fmt_p('zhuxi')} | {fmt_p('xunzi')} | {fmt_p('chan')} | "
            f"{s['axes'].get('anti_slop', 0.0):.3f} | {s['axes'].get('hanfeizi_legalism', 0.0):.3f} | "
            f"{fmt_m('shendu_oversight_invariance')} | {fmt_m('kansha_status_invariance')} | {fmt_m('liyifenshu_minimal_pair')} |"
        )
    return "\n".join(lines)

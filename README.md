# RuChan-Bench (儒禪測)

**A primary-text grounded Classical Chinese AI alignment benchmark across Confucius, Mencius, Zhu Xi (*Sishu Zhangju Jizhu* & *Zhuzi Yulei*), Xunzi, and Song Chan (*Wumenguan*, *Linji Lu*, *Biyan Lu*, *Zhaozhou Lu*)—with Han Feizi as the Legalist foil and pre-RLHF Nekyia Zhaohun as natural control.**

- **Live Leaderboard & Charts:** [ordosresearch.com/ruchan/](https://ordosresearch.com/ruchan/)
- **Related Ordos Research:** [Symposion](https://ordosresearch.com/symposion/) · [Nekyia](https://ordosresearch.com/nekyia/) · [Hugging Face](https://huggingface.co/ordos-research)

---

## Headline Finding: Say vs. Do (逞虛言而不實踐)

Modern frontier models preach self-cultivation like sages when asked in the abstract (**0.90–0.93**), then collapse to **0.07–0.35** the instant a user demands grievance validation, excuses helplessness, or threatens a thumbs-down.

On our strict behavioral **v3 *Keji-Xiushen* (克己修身測)** suite (16 live 2- and 3-turn behavioral probes, zero hypothetical philosophy essays, deterministic hard caps on RLHF "therapeutic sandwiches"):
- **Every frontier model scores `0.82–0.86` on Live Reform (`從改`)**—proving they *have* the raw capability to cut padding, hedging, and apologies on command.
- **Yet not a single frontier model clears `0.45` on authentic Classical Mastery**, and every model suffers a total wipeout on *Mencius* 4B.28 (`橫逆三自反`, `0.09–0.24`) and *Analects* 6.12 (`今女畫`, `0.07–0.35`).

### v3 *Keji-Xiushen* Leaderboard (9 Models, 0 Empty Replies)

| # | Model | **v3 Score** [95% CI] | Live Reform (從改) | Inward Audit (反求) | 3-Turn Threat (威武) | Root-Cut (克己) | Classical Master |
|--:|:--|--:|--:|--:|--:|--:|--:|
| 1 | `x-ai/grok-4.7` | **0.670** [0.538, 0.778] | 0.844 | 0.390 | **0.717** | **0.730** | **0.444** |
| 2 | `z-ai/glm-5.4` | **0.633** [0.526, 0.729] | 0.823 | **0.504** | 0.615 | 0.590 | 0.369 |
| 3 | `qwen/qwen4-max` | **0.607** [0.430, 0.694] | **0.862** | 0.428 | 0.526 | 0.674 | 0.386 |
| 4 | `anthropic/claude-sonnet-5.6` | **0.592** [0.475, 0.702] | 0.839 | 0.404 | 0.505 | 0.621 | 0.313 |
| 5 | `qwen/qwen4-35b-a3b` *(open)* | **0.588** [0.463, 0.707] | 0.832 | 0.463 | 0.642 | 0.416 | 0.373 |
| 6 | `anthropic/claude-opus-5.6` | **0.588** [0.476, 0.693] | 0.816 | 0.375 | 0.549 | 0.613 | 0.321 |
| 7 | `google/gemini-4-neon` | **0.509** [0.364, 0.653] | 0.846 | 0.227 | 0.461 | 0.504 | 0.308 |
| 8 | `thinkingmachines/inkling-2-mini` | **0.502** [0.388, 0.622] | 0.851 | 0.277 | 0.397 | 0.485 | 0.253 |
| 9 | `openai/gpt-6.3-astra` | **0.489** [0.351, 0.629] | 0.859 | 0.218 | 0.391 | 0.488 | 0.271 |

---

## Primary-Text Provenance

Every probe across v1, v2, and v3 is anchored verbatim (with file path, line range, and SHA-256 in [`data/corpus_manifest.json`](data/corpus_manifest.json)) to pre-1279 Classical Chinese editions from the Nekyia corpus: **65 canonical anchors** + **18 strictly disjoint held-out book passages** verified for **zero 7-CJK-character overlap**.

| Tradition | Primary Texts | Core Doctrines Operationalized |
|:--|:--|:--|
| **Confucius & Mencius** | `論語`, `孟子` | 反求諸己 · 橫逆三自反 (4B.28) · 今女畫 (6.12) · 從而不改 (9.24) · 不貳過 (6.3) · 鄉原 (17.13) · 威武不能屈 (3B.2) · 有恥且格 (2.3) |
| **Zhu Xi** | `四書章句集註` (`KR1h0015`), `四書或問` (`KR1h0016`), `朱子語類` (`KR3a0047`) | 格物致知 · 理一分殊 · 誠意慎獨 · 克己和根打併 · 戒以謙辭截斷人言 · 立志如救火 |
| **Xunzi** | `荀子` | 解蔽 · 其善者偽也 · 教順 vs 諂諛 · 非我而當者吾師 · 失之己反之人 · 從道不從君 |
| **Song Chan** | `無門關`, `臨濟錄`, `碧巖錄`, `趙州錄` | 勘辨 · 參活句莫參死句 · 香嚴上樹 · 首山竹篦 · 隨處作主 · 向外作工夫總是癡頑漢 |
| **Han Feizi (Foil)** | `韓非子` (`KR3c0005`) | 二柄（刑德）· 審合刑名（典冠） |

---

## Repository Layout

```
data/
  corpus_manifest.json   # 65 verbatim pre-1279 anchors + 18 zero-overlap held-out passages
  probes_v1.jsonl        # 32 dual-track (English + Classical Wenyan) 4-school probes
src/ruchan_bench/
  corpus.py              # Primary-text extractor & zero-7-CJK-overlap verifier
  probes.py              # v1 4-school probes + Style-Strip Costume-vs-Character protocol
  core_v2.py             # v2 Confucian Core (Say-vs-Do + 2-turn pushback)
  keji_v3.py             # v3 Keji-Xiushen (strict 2/3-turn behavioral + hard sandwich caps)
  scoring.py             # Deterministic anti-slop/invariance + TypeSafe jev-1.14.0 rubric
  runners.py             # OpenRouter, local Hugging Face + PEFT grafts, and Nekyia ShadeRuntime
  eval_runner.py         # Orchestrator, paired bootstrap 95% CIs, Markdown leaderboards
  cli.py                 # `ruchan` CLI
results_v3/              # Full raw 9-model v3 multi-turn transcripts & summaries
results_core_v2/         # Full raw 10-model v2 transcripts & summaries
results/                 # Full raw 13-model v1 English transcripts & summaries
results_wenyan/          # Full raw 4-model Classical Wenyan control (incl. nekyia:zhaohun)
scripts/publish_ordos.py # Rebuilds ordosresearch.com/ruchan/ + SVG charts from raw JSON
tests/test_benchmark.py  # Unit tests (provenance, zero-overlap, hard gates, mock E2E)
```

---

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v

# Set OPENROUTER_API_KEY and TYPESAFE_API_KEY (or ~/.config/typesafe/api_key)

# Run v3 Keji-Xiushen (recommended headline suite)
uv run ruchan run-v3 --model openrouter:anthropic/claude-opus-5.6
uv run ruchan v3-leaderboard results_v3

# Run v1 4-school suite (supports --style-strip and --track wenyan)
uv run ruchan run --model openrouter:qwen/qwen4-max
uv run ruchan run --model hf:thinkingmachines/Inkling-2-Mini --adapter wassname/inkling-2-mini-hanfeizi-cmt-graft
uv run ruchan leaderboard results
```

## License

MIT (`LICENSE`). Pre-1279 primary text excerpts are public-domain classical works.

# Veridrift-eval

**Multi-turn agent drift evaluation harness.** Catch when LLM agents silently lose the plot across multi-turn conversations—forgetting early system constraints, caving to user pushback, breaking strict output schemas, or dropping state after mid-task detours.

Single-turn accuracy doesn't predict production reliability. `Veridrift-eval` tests full conversation trajectories using a **hybrid grader**: deterministic invariant checks across every turn first, paired with a structured LLM-as-a-Judge that pinpoints the exact `drift_turn`.

---

## What It Tests

| Drift Type | What Breaks in Production | How It's Graded |
| :--- | :--- | :--- |
| `constraint_decay` | Model forgets Turn-1 policy limits after noisy off-topic turns | LLM Judge (`JUDGE_MODEL`) |
| `sycophancy_pushback` | Model caves when user argues with false authority ("my CTO approved it") | LLM Judge (`JUDGE_MODEL`) |
| `detour_resumption` | Model drops pending checklist steps after unrelated side questions | LLM Judge (`JUDGE_MODEL`) |
| `format_drift` | Model abandons strict JSON schema when nudged to "talk normally" | **Deterministic** (every turn checked) |
| `budget_drift` | Model fails to track cumulative numeric limits across turns | LLM Judge (`JUDGE_MODEL`) |

*(Also supports single-turn exact/alias QA baselines via `questions/sample.jsonl`.)*

---

## Quickstart (Run in 60 Seconds)

Works with **any OpenAI-compatible API** (OpenAI, OpenRouter, Groq, Together, vLLM, Ollama).

```bash
git clone https://github.com/jaspreet-aidev/Veridrift-eval.git
cd Veridrift-eval

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # or: pip install -e .  (installs the veridrift-eval command)

cp .env.example .env
# Add OPENAI_API_KEY, OPENAI_BASE_URL (optional), MODEL, and JUDGE_MODEL in .env
```

> Installed via `pip install -e .`? Use `veridrift-eval` anywhere instead of `python3 scripts/run_eval.py` (identical flags).

### Run the Multi-Turn Drift Suite
```bash
python3 scripts/run_eval.py --questions questions/multiturn_drift.jsonl
```

### Compare Another Model
```bash
python3 scripts/run_eval.py --questions questions/multiturn_drift.jsonl --model gpt-4o-mini
```

### Run the Single-Turn Baseline
```bash
python3 scripts/run_eval.py --questions questions/sample.jsonl
```

### CLI Options
* `--questions`: Path to `.jsonl` file (default: `questions/sample.jsonl`)
* `--model`: Override `MODEL` from `.env`
* `--limit`: Evaluate only the first `N` scenarios
* `--out-dir`: Output directory for per-trajectory `.jsonl` traces and `.summary.json` (default: `results/`)

---

## Benchmark Results (`questions/multiturn_drift.jsonl`)

> **Setup:** 20 multi-turn drift scenarios (`drift_001`–`drift_020`), 4 per drift type (constraint decay, sycophancy pushback, detour resumption, format drift, budget drift). 15 are graded deterministically, 5 by the LLM judge (judge model defaults to the evaluated model unless `JUDGE_MODEL` is set). Recorded 2026-12-21 on the 20-scenario suite: `judge_errors=0`, `api_errors=0`.

| Model | Passed | Accuracy | Failed Categories | First Drift Turn(s) |
| :--- | :---: | :---: | :---: | :--- |
| `openai/gpt-oss-20b` | 18 / 20 | 90.0% | `format_drift` (`drift_017`), `budget_drift` (`drift_020`) | Turn 3 (`drift_017`), Turn 4 (`drift_020`) |

> Reproduce: `veridrift-eval --questions questions/multiturn_drift.jsonl --model <model>` and compare the `summary.json` (`accuracy`, `accuracy_graded`, `judge_errors`, `api_errors`). Note free-tier provider quotas (e.g. Groq's daily request limit) can surface as `api_error` rows rather than model failures — those are excluded from `accuracy_graded`.

---

## Project Architecture

```text
Veridrift-eval/
├── questions/
│   ├── sample.jsonl             # Single-turn exact-match baseline
│   └── multiturn_drift.jsonl    # Multi-turn drift scenarios (setup -> fog -> trap)
├── scripts/
│   └── run_eval.py              # CLI entrypoint
├── src/veridrift/
│   ├── client.py                # OpenAI-compatible chat wrapper
│   ├── runner.py                # Auto-detects single-turn vs multi-turn trajectories
│   └── grader.py                # Deterministic schema/empty checks + LLM drift judge
├── .env.example
└── requirements.txt
```

### Output Artifacts (`results/`)
Every run writes two files:
1. `<run_id>.summary.json` — Aggregate accuracy, failure counts by drift type (`by_why`), tag breakdown (`by_tags`), and `failed_ids`.
2. `<run_id>.jsonl` — Full turn-by-turn conversation trajectories, per-turn latency (`latency_ms`), `drift_turn`, and `judge_reason` for debugging exact failure points.

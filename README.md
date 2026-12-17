# Veridrift-eval

Small harness: load questions, call an OpenAI-compatible model, grade against gold answers, report **where** (id / tags) and **how** (why code) the model was wrong.

```
questions JSONL  →  scripts/run_eval.py  →  API  →  grader  →  results/*.jsonl + *.summary.json
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY`. Optional: `OPENAI_BASE_URL` (Groq, Together, local vLLM) and `MODEL`.

## Run

```bash
python scripts/run_eval.py --questions questions/sample.jsonl
```

Flags: `--limit N`, `--model NAME`, `--out-dir DIR`.

## Questions

One JSON object per line:

```json
{"id": "geo-1", "question": "What is the capital of France?", "gold": "Paris", "aliases": ["paris, france"], "tags": ["geo"]}
```

The model sees only `question`. `gold` and `aliases` are for grading.

## Grading

Answers are lowercased, punctuation stripped, whitespace collapsed. Match to gold or any alias is **correct**.

On a miss, `why` is one of:

| why | meaning |
| --- | --- |
| `empty` | no answer |
| `refusal` | “I can’t” / “I don’t know” |
| `format` | gold appears inside a longer answer |
| `mismatch` | different content |

## Output

Each run writes two files under `results/` (gitignored):

- `{run_id}.jsonl` — one row per question: `id`, `question`, `gold`, `prediction`, `correct`, `why`, `latency_ms`, `model`, `tags`
- `{run_id}.summary.json` — `total`, `accuracy`, `by_why`, `by_tags`, `failed_ids`

Read the summary for accuracy and failure mix. Open the JSONL and filter `correct: false` to inspect predictions.


Clean setup for my laptop usng .env 
     
     cd /home/jaspreet/Repos/Veridrift-eval
    source .venv/bin/activate
    python scripts/run_eval.py --questions questions/sample.jsonl --model openai/gpt-oss-20b

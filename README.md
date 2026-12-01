```markdown
# LMS Assist — CSC2115 Prompt Engineering (Advent 2026)

AI co-pilot for Lakeview Members SACCO: triage, RAG-grounded policy answers, tool-using agents (loan calc, verified account lookup, escalation), evaluation, and safety[cite: 9].

**Primary local model:** Ollama (`gemma2:9b`, 5.4 GB at `http://localhost:11434/v1` from Task 3 onward after encountering `404` on retired `gemini-2.0-flash` and `503 UNAVAILABLE` cloud capacity spikes)[cite: 8, 9].  
**Cloud / secondary option:** Gemini (used `gemini-4-hydrogen` on Task 2) or OpenAI via `src/llm_config.py`[cite: 8, 9].

> Note: Local Ollama (`gemma2:9b`) incurs `$0.00` per-token API cost and avoids rate limits, though local inference is slower per call than hosted APIs; switch providers intentionally in `src/llm_config.py` or environment variables as needed[cite: 8, 9].

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Local Ollama (default in `src/llm_config.py` from Task 3 onward)

```bash
# install from [https://ollama.com](https://ollama.com) then:
ollama pull gemma2:9b
export LMS_PROVIDER=ollama
export OLLAMA_MODEL=gemma2:9b
export OLLAMA_BASE=http://localhost:11434/v1

```

### Gemini (optional)

```bash
export LMS_PROVIDER=gemini
export GOOGLE_API_KEY=your_key_here
# optional: export GEMINI_MODEL=gemini-4-hydrogen

```

### OpenAI (optional)

```bash
export LMS_PROVIDER=openai
export OPENAI_API_KEY=your_key_here

```

**Never commit API keys.** Use environment variables or a local `.env` that is gitignored.

## Project layout

```text
data/             appendix_a.txt, clauses JSON, messages.json, members.json
prompts/          system + triage + judge prompts; prompts.md (D3)
src/              tools.py (Task 5), llm_config.py, paths.py
tasks_notebooks/  01–08 task notebooks
results/          triage CSV, tickets, eval outputs
reports/ slides/  final report and presentation slides

```

## How notebooks access content

Notebooks sit under `tasks_notebooks/`. They resolve the project root and load files:

```python
from paths import project_root, load_json, load_text
ROOT = project_root()
messages = load_json("data/messages.json")
system = load_text("prompts/lms_assist_system_v1.txt")

```

Tools:

```python
import sys
sys.path.insert(0, str(ROOT / "src"))
from tools import search_policy, get_member_account, compute_loan, escalate_to_human

```

## Run order

1. `01_foundations.ipynb` — tokens, temperature, RAG rationale
2. `02_persona_and_system_prompt.ipynb` — system prompt tests on M1/M4/M8/M9 (`gemini-4-hydrogen`)
3. `03_message_triage_classifier.ipynb` — zero vs few-shot on `gemma2:9b` (equal `11/12` accuracy); writes `results/triage_results.csv`
4. `04_grounded_answers_reasoning.ipynb` — RAG (`A2.1`, `A4.1`–`A4.2`), CoT, reducing-balance instalments (`M12`), refuse-unknown
5. `05_agentic_workflow.ipynb` — four tools + event-loop-safe async execution & `results/tickets.csv` escalation
6. `06_evaluation.ipynb` — full 15-case evaluation (`M1`–`M12` + `E1`–`E3`) with safe template rendering and self-bias audit notes
7. `07_optimisation_memo_notes.ipynb` — local Ollama latency/cost trade-offs, fine-tuning vs. RAG/tools, RLHF memo
8. `08_redteam_ethics.ipynb` — injection, `A8.1`/`A8.2` third-party/spouse refusal guardrails (`M4`), and privacy/ethics checks

## Deliverables mapping

| Deliverable           | Location                                                                             |
| --------------------- | ------------------------------------------------------------------------------------ |
| D2 Code               | this repo + `README.md`                                                            |
| D3 `prompts.md`     | `prompts/prompts.md`                                                               |
| D4 eval               | `results/triage_results.csv`, `results/eval_sample.csv`, `results/tickets.csv` |
| D6 AI-use log         | `ai_use_log.md`                                                                    |
| D1 report / D5 slides | `reports/` and `slides/`                                                         |

 |

## Class pattern

Task 5 follows the course agent notebooks (`basic_chat` → tools via `@function_tool` / `AGENT_TOOLS` → `Agent` + async `Runner.run` with explicit tool fallback when a local model lacks native tool-calling support).

```

```

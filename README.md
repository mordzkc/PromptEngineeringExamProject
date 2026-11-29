# LMS Assist — CSC2115 Prompt Engineering (Advent 2026)

AI co-pilot for Lakeview Members SACCO: triage, RAG-grounded policy answers, tool-using agents (loan calc, verified account lookup, escalation), evaluation, and safety.

**Primary model:** Gemini (`gemini-2.0-flash` via Google OpenAI-compatible API).  
**Low-cost alternative:** Ollama (local).

> Note: If you generate long reports or bulk evaluations with a paid cloud model, switch provider intentionally — cloud APIs incur higher cost than local Ollama.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Gemini (default)

```bash
export LMS_PROVIDER=gemini
export GOOGLE_API_KEY=your_key_here
# optional: export GEMINI_MODEL=gemini-2.0-flash
```

### Ollama alternative (no cloud token cost)

```bash
# install from https://ollama.com then:
ollama pull llama3.2
export LMS_PROVIDER=ollama
export OLLAMA_MODEL=llama3.2
# Ollama OpenAI-compatible API defaults to http://localhost:11434/v1
```

### OpenAI (optional)

```bash
export LMS_PROVIDER=openai
export OPENAI_API_KEY=your_key_here
```

**Never commit API keys.** Use environment variables or a local `.env` that is gitignored.

## Project layout

```
data/           appendix_a.txt, clauses JSON, messages.json, members.json
prompts/        system + triage + judge prompts; prompts.md (D3)
src/            tools.py (Task 5), llm_config.py, paths.py
tasks_notebooks/  01–08 task notebooks
results/        triage CSV, tickets, eval outputs
reports/ slides/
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
2. `02_persona_and_system_prompt.ipynb` — system prompt tests on M1/M4/M8/M9  
3. `03_message_triage_classifier.ipynb` — zero vs few-shot; writes `results/triage_results.csv`  
4. `04_grounded_answers_reasoning.ipynb` — RAG, CoT, refuse-unknown  
5. `05_agentic_workflow.ipynb` — four tools + agent runs  
6. `06_evaluation.ipynb` — rubric / LLM-as-judge sample  
7. `07_optimisation_memo_notes.ipynb` — hooks for the board memo  
8. `08_redteam_ethics.ipynb` — injection and privacy attacks  

## Deliverables mapping

| Deliverable | Location |
|-------------|----------|
| D2 Code | this repo + README |
| D3 prompts.md | `prompts/prompts.md` |
| D4 eval | `results/triage_results.csv`, `results/eval_sample.csv` |
| D6 AI-use log | `ai_use_log.md` |
| D1 report / D5 slides | write under `reports/` and `slides/` |

## Class pattern

Task 5 follows the course agent notebooks (`basic_chat` → tools via `@function_tool` → `Agent` + `Runner`).

# SmartDesk AI

IT & HR help desk agent for the fictional Acme Corp. It answers from a 40-entry knowledge base with
citations, says "I don't know" when the answer isn't there, files tickets after explicit confirmation,
and reports ticket status. Built from `SmartDesk_AI_Design_and_Code.md`.

## Run

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Open http://localhost:8000 (API docs at `/docs`). The first run creates a virtual environment in
`~\.venvs\smartdesk-ai` (outside OneDrive) and builds the search index. Stop with Ctrl+C.

## Keys (`.env`, or environment variables)

| Setting | Use |
|---|---|
| `OPENAI_API_KEY` | Required: embeddings |
| `ANTHROPIC_API_KEY` | Claude for chat and grading. Without it, `LLM_PROVIDER=auto` uses OpenAI `gpt-4o` |
| `TICKET_BACKEND=github`, `GITHUB_TOKEN`, `GITHUB_REPO` | Live tickets as GitHub Issues. Default is a local mock file |

Environment variables win over `.env`. Restart after changing either. `/health` shows the active model.

## Live GitHub tickets

1. Create a **private** repository, e.g. `smartdesk-tickets`.
2. Create a fine-grained token limited to that repository with **Issues: Read and write**.
3. In `.env`, set `TICKET_BACKEND=github`, `GITHUB_TOKEN` and `GITHUB_REPO=owner/name` (remove the leading `# `).
4. Check it: `& "$HOME\.venvs\smartdesk-ai\Scripts\python.exe" -m app.tickets.check_github`
   (files one test issue, then closes it), and restart the app.

## Test and evaluate

```powershell
$py = "$HOME\.venvs\smartdesk-ai\Scripts\python.exe"
& $py -m pytest -q              # offline
& $py -m eval.run_eval          # uses the APIs; add --mode dense|bm25 or --no-grader
& $py -m app.kb.ingest          # rebuild after editing data/knowledge_base.json, then restart
```

Results on 2026-12-15 with the `gpt-4o` grader (23 cases):

| Config | Hit@4 | Escalation acc. | False-answer rate | Near-miss caught |
|---|---|---|---|---|
| dense, threshold only | 12/12 | 70% | 64% | 0/4 |
| bm25, threshold only | 12/12 | 74% | 55% | 0/4 |
| hybrid, threshold only | 12/12 | 70% | 64% | 0/4 |
| **hybrid + grader** | 12/12 | 100% | 0% | 4/4 |

## Changes from the design document

- `app/llm.py` builds all chat models. For Claude it drops `temperature`, uses JSON-schema output instead
  of forced tool calls, and raises `max_tokens`; current Claude models reject or truncate the original
  settings. It also adds the OpenAI fallback.
- Sessions and mock ticket creation are locked, so a double click can't file two tickets.
- Citations no longer carry over to later replies; failed LLM calls return a friendly message and
  leave the history valid.
- GitHub backend: ticket IDs must be numeric, and a reporter marker typed into a description is ignored.
- Paths are absolute, the eval prints correctly on Windows, the UI is restyled, and
  `tests/test_hitl.py` covers the confirmation gate.

Known limitations: no authentication (email is self-declared) and in-memory sessions.

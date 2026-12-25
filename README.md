# SmartDesk AI — IT & HR Help Desk Agent
### Design, structure and setup guide

**Stack:** Anthropic Claude (LLM) · LangChain (tool calling) · OpenAI (embeddings) · ChromaDB (vector store) · BM25 (sparse search) · FastAPI (API + web UI) · GitHub Issues (ticketing, with a mock fallback)

**Live demo:** http://44.220.151.76/ (live since December 20, 2026, on AWS EC2; the lab server is temporary, so the link may stop working)

**Eval result:** the grader cut false answers from 64% to 0% on a 23-question test set and caught 4 of 4 near misses. See the [results](#results) and [what they could mean for the business](#what-this-could-mean-for-the-business).

---

## Table of contents

1. [Problem and goals](#1-problem-and-goals)
2. [Architecture](#2-architecture)
3. [Key design decisions](#3-key-design-decisions)
4. [Escalation logic (how the agent knows it doesn't know)](#4-escalation-logic)
5. [Project structure](#5-project-structure)
6. [Step 1 — Environment setup](#step-1--environment-setup)
8. [Step 3 — Knowledge base (with deliberate gaps)](#step-3--knowledge-base-with-deliberate-gaps)
9. [Step 4 — Ingestion into ChromaDB](#step-4--ingestion-into-chromadb)
10. [Step 5 — Hybrid retriever (dense + BM25 + RRF)](#step-5--hybrid-retriever-dense--bm25--rrf)
11. [Step 6 — Escalation policy](#step-6--escalation-policy)
12. [Step 7 — Ticketing layer (GitHub Issues + mock)](#step-7--ticketing-layer)
13. [Step 8 — Agent (Claude + LangChain tools)](#step-8--agent-claude--langchain-tools)
14. [Step 9 — FastAPI backend](#step-9--fastapi-backend)
15. [Step 10 — Web chat UI](#step-10--web-chat-ui)
16. [Step 11 — Tests](#step-11--tests)
17. [Step 12 — Evaluation pipeline](#step-12--evaluation-pipeline)
18. [Step 13 — Run it and demo script](#step-13--run-it-and-demo-script)
19. [Rubric mapping](#rubric-mapping)

---

## 1. Problem and goals

Employees raise tickets for questions that are already answered in wikis and policy documents (password resets, VPN, leave, reimbursements). Support staff spend their time pasting links.

SmartDesk AI sits between employees and the support team and does three things:

| # | Capability | Type | Summary |
|---|-----------|------|---------|
| 1 | **RAG answer** | Read (KB) | Hybrid search (dense + BM25) over a 40-entry IT/HR knowledge base. Answers are grounded in the retrieved chunks and cite them. When confidence is low, it says **"I don't know"**. |
| 2 | **Ticket creation** | Write (external API) | Collects email, summary, description, category (IT/HR) and priority. Shows a **human-in-the-loop confirmation card**, then submits and returns the ticket ID and link. |
| 3 | **Ticket status** | Read (external API) | Looks up tickets by email. If there are several, it lists them and asks the employee to pick one. Reports status and team comments. |

**Success criteria**
- Correct, cited answers for questions the KB covers.
- An honest "I don't know" plus a ticket offer for questions the KB doesn't cover, **including near-misses** (related topic, but the specific answer is missing).
- No ticket is created without an explicit confirmation, which the code enforces (it does not rely on the LLM).
- Ticket lookups work for 0, 1 and several tickets.

---

## 2. Architecture

```mermaid
flowchart LR
    U[Employee<br/>Browser UI] -->|POST /chat| API[FastAPI]
    U -->|POST /tickets/confirm| API
    API --> AG[SmartDesk Agent<br/>Claude via LangChain<br/>tool-calling loop]
    AG -->|tool| T1[search_knowledge_base]
    AG -->|tool| T2[draft_ticket]
    AG -->|tool| T3[lookup_tickets]
    AG -->|tool| T4[get_ticket_details]
    T1 --> HR[Hybrid Retriever]
    HR --> CH[(ChromaDB<br/>OpenAI embeddings)]
    HR --> BM[BM25 index]
    T1 --> ESC[Escalation Policy<br/>threshold + Claude grader]
    T2 --> SESS[(Session state<br/>pending_ticket)]
    API -->|on confirm only| TC[Ticket Client]
    T3 --> TC
    T4 --> TC
    TC --> GH[GitHub Issues API]
    TC -.fallback.-> MK[(Mock JSON store)]
```

### Ticket creation sequence (human-in-the-loop)

```mermaid
sequenceDiagram
    participant E as Employee
    participant A as Agent (Claude)
    participant S as Session state
    participant API as FastAPI
    participant T as Ticketing API
    E->>A: "How do I get a Linux laptop?"
    A->>A: search_knowledge_base → answerable=false
    A-->>E: "I don't know — not in our KB. Want me to file a ticket?"
    E->>A: "Yes" + email / details
    A->>S: draft_ticket(...) (NOT submitted)
    API-->>E: Reply + confirmation card
    E->>API: POST /tickets/confirm {approve: true}
    API->>T: create_ticket(draft)
    T-->>API: id + url
    API-->>E: "Ticket #42 created: <link>"
```

---

## 3. Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Agent framework | **LangChain** `bind_tools` with a small hand-written tool loop | Every step is visible, which makes debugging easy, and it works across LangChain versions. Claude handles multi-step tool use well. |
| LLM | **Claude** (`claude-sonnet-5-5`) through `langchain-anthropic` | Strong tool use, follows the "don't invent answers" instruction well. Used both for chat and as the answerability grader. |
| Embeddings | **OpenAI** `text-embedding-3-small` | Cheap and good quality, and the program provides the key. |
| Vector DB | **ChromaDB** (local, persistent, cosine) | No infrastructure to run, works well with LangChain. |
| Search | **Hybrid**: dense + BM25 fused with Reciprocal Rank Fusion (RRF). Dense-only and BM25-only modes stay available for comparison. | Dense search handles paraphrases ("can't log in"). BM25 handles exact terms ("GlobalProtect", "Concur", "Form 12B"). |
| Chunking | One KB entry = one chunk (entries are 60–150 words) | Each policy entry is already a self-contained unit. Longer PDFs would use `RecursiveCharacterTextSplitter` (500 tokens, 50 overlap). |
| Ticketing | **GitHub Issues** (free, simple Personal Access Token auth) plus a **mock backend** behind the same interface | The live integration earns full marks, and the mock keeps development and grading working without a token (the rubric gives partial credit for mocks). |
| HITL | The ticket is **drafted** by a tool and **submitted** only by an API endpoint the user triggers | Enforced in code, so a prompt injection or an LLM mistake can't file a ticket. |
| Memory | In-memory session store keyed by `session_id` | Enough for the assignment. Swap in Redis for production. |

---

## 4. Escalation logic

The project hinges on this question: **how does the agent know when it doesn't know?** SmartDesk uses **three layers combined**, ordered from cheapest to most expensive:

```
                 ┌─────────────────────────────────────────┐
 query ───────►  │ Layer 1: No-retrieval fallback          │  no chunks → ESCALATE
                 ├─────────────────────────────────────────┤
                 │ Layer 2: Retrieval-score threshold       │  top cosine < 0.30 → ESCALATE
                 │   (dense cosine similarity of top chunk) │  ≥ 0.55 → "high", else "medium"
                 ├─────────────────────────────────────────┤
                 │ Layer 3a: Claude answerability grader    │  "Do these chunks actually answer
                 │   (structured output: answerable, ids)   │   THIS question?" no → ESCALATE
                 ├─────────────────────────────────────────┤
                 │ Layer 3b: LLM self-assessment in the     │  "Answer ONLY from chunks; if they
                 │   answering system prompt                │   don't cover it, say I don't know"
                 └─────────────────────────────────────────┘
```

**Why not use only a threshold?** Near-miss questions break thresholds. "Can I get a **Linux** laptop?" scores high against the *Laptop refresh (Windows/Mac only)* entry, because the vectors are similar even though the answer isn't in the KB. The grader in Layer 3a catches these.

**Why not use only an LLM?** The grader costs an LLM call per query and can be over-generous. The threshold rejects obvious out-of-scope queries ("what's the canteen menu") for free.

**Why keep the threshold low (0.30)?** A false "I don't know" is cheap: the user files a ticket. A false answer (a hallucinated policy) is expensive. So the grader makes the final decision and the threshold only filters out clear misses. Tune both values with the eval script (Step 12).

---

## 5. Project structure

```
smartdesk-ai/
├── .env.example
├── requirements.txt
├── README.md
├── data/
│   ├── knowledge_base.json        # 40 entries (20 IT, 20 HR) + documented gaps
│   └── mock_tickets.json          # auto-created by the mock backend
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py                    # FastAPI app
│   ├── gaps.py                    # knowledge-gap log, grouping, ranking
│   ├── gap_page.py                # report page
│   ├── kb/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── ingest.py              # python -m app.kb.ingest
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py           # dense + BM25 + RRF
│   │   └── escalation.py          # 3-layer escalation policy
│   ├── tickets/
│   │   ├── __init__.py            # factory
│   │   ├── models.py
│   │   ├── mock_client.py
│   │   └── github_client.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   ├── tools.py
│   │   └── agent.py
│   └── static/
│       └── index.html             # chat UI
├── eval/
│   ├── test_cases.json
│   └── run_eval.py
└── tests/
    ├── test_escalation.py
    └── test_tickets.py
```

---

## Step 1 — Environment setup

```bash
git clone https://github.com/debduttachattopadhyay/smartdesk-ai
cd smartdesk-ai
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

- **`requirements.txt`**: Python dependencies.
- **`.env.example`**: template for settings: API keys, models, retrieval thresholds and ticketing backend. Copy it to `.env` and fill in your keys.

---

## Step 3 — Knowledge base (with deliberate gaps)

There are 40 synthetic entries for a fictional company, **Acme Corp**: 20 IT and 20 HR. They are written to sound like real policy (specific numbers, systems and deadlines), so each answer can be checked.

### Deliberate gaps (the KB does NOT contain these)

| Gap type | Example question | Why it's a good test |
|---|---|---|
| **Out of scope** | "What's the canteen menu today?" | Should fail the threshold (Layer 2). |
| **Missing topic** | "Does Acme offer relocation assistance?" | No entry exists. |
| **Missing topic** | "How do my stock options vest?" | No entry exists. |
| **Missing topic** | "Is there a sabbatical program?" | No entry exists, but it's close to the leave entries. |
| **Missing topic** | "Does Acme sponsor work visas?" | No entry exists. |
| **Missing topic** | "Is there a gym membership benefit?" | No entry exists, but it's close to the L&D and benefits entries. |
| **Near-miss** | "Can I get a Linux laptop?" | IT-007 covers Windows/Mac only. Tests the grader (Layer 3a). |
| **Near-miss** | "How do I set up VPN on my iPad?" | IT-004 covers Windows/Mac laptops only. |
| **Near-miss** | "How many days of unpaid leave can I take?" | Leave entries exist, but unpaid leave isn't covered. |
| **Near-miss** | "What's the per diem for international travel?" | HR-009 covers domestic travel only. |

- **`data/knowledge_base.json`**: the 40 entries, each with an ID, category, title and content.
- **`app/kb/loader.py`**: loads the entries and turns each one into a single chunk, with the title included so it is searchable.

---

## Step 4 — Ingestion into ChromaDB

- **`app/kb/ingest.py`**: embeds the knowledge base and builds (or rebuilds) the Chroma index, using cosine similarity.

---

## Step 5 — Hybrid retriever (dense + BM25 + RRF)

**Algorithm**
1. **Dense:** Chroma cosine similarity search, top 8. The **top dense score is the confidence signal**.
2. **Sparse:** BM25Okapi over the same chunks (tokenized, stopwords removed), top 8 with score > 0.
3. **Fusion:** Reciprocal Rank Fusion, `score = Σ 1/(60 + rank)`. RRF uses ranks rather than raw scores, so the dense and BM25 scales don't need to be compatible.
4. Return the top-k fused chunks, each with its dense, BM25 and fused scores (useful for debugging and the eval report).

- **`app/rag/retriever.py`**: implements the dense, BM25 and hybrid search modes.

---

## Step 6 — Escalation policy

- **`app/rag/escalation.py`**: applies the layers from [Escalation logic](#4-escalation-logic) in order. If the grader fails, it escalates to be safe.

---

## Step 7 — Ticketing layer

Both backends implement the same interface, so the agent never knows which one it is talking to.

- **`app/tickets/models.py`**: ticket data models, input validation and the shared client interface.
- **`app/tickets/mock_client.py`**: stores tickets in a local JSON file, seeded with sample tickets for testing.
- **`app/tickets/github_client.py`**: stores tickets as GitHub Issues.
- **`app/tickets/__init__.py`**: picks the backend from the `TICKET_BACKEND` setting.

---

## Step 8 — Agent (Claude + LangChain tools)

### Tool design

| Tool | Purpose | Guardrail |
|---|---|---|
| `search_knowledge_base(query)` | Retrieval and the escalation decision | Returns `answerable=false` with **no chunks** when escalating, so the model has nothing to hallucinate from. |
| `draft_ticket(email, summary, description, category, priority)` | Saves a **draft** in session state | Pydantic validation (email, lengths, enums). **Does not submit anything.** |
| `lookup_tickets(email)` | Lists a user's tickets | Returns a numbered list so the user can choose one. |
| `get_ticket_details(ticket_id, email)` | Status and comments | Checks that the ticket belongs to that email, so one employee can't read another's tickets. |

- **`app/agent/prompts.py`**: the system prompt: answer only from the knowledge base, cite sources, and offer a ticket when the answer isn't there.
- **`app/agent/tools.py`**: the four tools above and the session state.
- **`app/agent/agent.py`**: the tool-calling loop, and the confirmation gate that is the only way to submit a ticket.

---

## Step 9 — FastAPI backend

### Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/` | – | Chat UI |
| `GET` | `/health` | – | Backend and search-mode info |
| `POST` | `/chat` | `{session_id, message}` | `{reply, pending_ticket, sources}` |
| `GET` | `/reports/gaps` | `?days=7` (1–90) | Knowledge-gap report page |
| `GET` | `/reports/gaps.json` | `?days=7` (1–90) | The same report as JSON |
| `POST` | `/tickets/confirm` | `{session_id, approve}` | `{reply, ticket}` |
| `DELETE` | `/sessions/{session_id}` | – | Resets the conversation |

- **`app/main.py`**: the FastAPI app and the endpoints above.

### Knowledge-gap report

Open `/reports/gaps` to see what the knowledge base couldn't answer, split into IT, HR and "To triage", with the most-asked topics first.

- **What is logged:** each search the escalation policy rejects. Answered questions and grader outages are not logged. The text is the agent's search phrase, which may be shorter than what the employee typed.
- **Grouping:** similar wordings are merged using embeddings (cosine 0.60 or higher). On a small set of paraphrases, a lower cutoff merged more real duplicates but also more different topics. The report lists the merged wordings so mistakes are visible.
- **Ranking:** by number of conversations, so one person repeating a question can't push it to the top.
- **Privacy:** no email, session ID or chat history is stored, and emails and long numbers are removed from the text. Names are not removed. Entries are deleted after 90 days, the next time a gap is logged.
- **Access:** anyone with the link can open the report, with no sign-in. To restrict it, set `REPORT_PASSWORD` in `.env` and restart; any username works.
- **Not included:** cases where the policy allows a question but the model still says "I don't know", and off-topic questions the agent declines without searching. The report is a web page; it isn't emailed.

Code: `app/gaps.py` (log, grouping, ranking) and `app/gap_page.py` (page).

---

## Step 10 — Web chat UI

- **`app/static/index.html`**: single-page chat UI with source citations and a ticket confirmation card (Confirm / Cancel).

---

## Step 11 — Tests

These run offline: no API keys are needed, because the grader is disabled and the mock backend is used.

- **`tests/test_escalation.py`**: checks the no-result fallback and the score thresholds.
- **`tests/test_gaps.py`**: checks what is logged, grouping, ranking, redaction, retention and report access.
- **`tests/test_tickets.py`**: checks email validation, ticket creation and lookup, and users with several tickets.

Run: `pytest -q`

---

## Step 12 — Evaluation pipeline

- **`eval/test_cases.json`**: 23 test questions: 12 the knowledge base can answer and 11 it can't.
- **`eval/run_eval.py`**: reports escalation accuracy, false-answer rate, false-escalation rate and retrieval hit rate for each search mode, with or without the grader.

### Results

Run on December 25, 2026 with `gpt-4o` as the grader (the model the live demo uses), `text-embedding-3-small`, threshold 0.30 and top-k 4. The set has 23 questions: 12 the knowledge base can answer and 11 it can't.

| Config | Hit@4 | Escalation accuracy | False-answer rate | False-escalation rate | Near misses caught |
|---|---|---|---|---|---|
| dense, threshold only | 12/12 | 70% | 64% (7/11) | 0% | 0/4 |
| bm25, threshold only | 12/12 | 74% | 55% (6/11) | 0% | 0/4 |
| hybrid, threshold only | 12/12 | 70% | 64% (7/11) | 0% | 0/4 |
| dense + grader | 12/12 | 100% | 0% (0/11) | 0% | 4/4 |
| bm25 + grader | 12/12 | 100% | 0% (0/11) | 0% | 4/4 |
| **hybrid + grader (final)** | 12/12 | **100%** | **0% (0/11)** | 0% | **4/4** |

- **False answer:** the policy lets a question through when it should say "I don't know". This is the costly error.
- **False escalation:** the policy says "I don't know" when the answer is in the knowledge base.

The final config gave the same result in three runs.

**Is the grader being coached?** Its prompt uses Linux laptops and international travel as examples, and both are also near-miss test questions. With those examples removed, hybrid + grader still scored 100% and caught 4/4.

### What the results show

1. **Finding the right policy is not the hard part. Knowing when it doesn't answer the question is.** Every config retrieved the right entry 12 times out of 12, yet without the grader most unanswerable questions got through.
2. **No threshold fixes this.** Answerable questions score 0.52–0.68, but "How many days of unpaid leave can I take?" scores 0.60 and isn't covered. The best possible cutoff on this set (about 0.52) still lets 3 of 11 through.
3. **A high similarity score is not confidence.** Relocation (0.57), international per diem (0.57) and unpaid leave (0.60) all pass the 0.55 "high" mark, and none of them is covered.
4. **The threshold still earns its place as a cost filter.** It rejected 4 of the 11 unanswerable questions without a grader call.
5. **Hybrid search shows no advantage here.** All three modes find every answer, so this set is too easy to separate them.

### What this could mean for the business

The first feature is now built. The others are proposals based on the results.

| Priority | Feature | Evidence | Business value | How to measure it |
|---|---|---|---|---|
| 1 | **Knowledge-gap report ([built](#knowledge-gap-report)):** log each "I don't know", group by topic, and show HR and IT a weekly list of policies to write | 9 of the 11 unanswerable questions are genuine HR/IT topics, not noise | Turns every miss into a content backlog, so the same question stops becoming a ticket | Repeat questions per gap; tickets avoided after an entry is added |
| 2 | **Partial answers for near misses:** "We cover VPN on Windows and Mac, but not iPad", plus a ticket sent to the right team | The grader caught 4/4 and gives a reason each time | A more useful reply than a flat "I don't know", and better tickets for support | Share of near misses that become tickets; time to resolve |
| 3 | **Quality gate for changes:** run this eval whenever the knowledge base, prompt or model changes, and block the release if any false answer appears | Removing one layer moves the false-answer rate from 0% to 64% | Policy content can be updated often without silently breaking trust | False-answer rate per release |
| 4 | **Stricter handling of sensitive topics:** pay, leave and visa answers get a second check or human review | The highest-scoring wrong pass was a leave question (0.60) | Fewer wrong answers where a mistake costs money or creates legal risk | False answers by topic |

**Recommended next step:** partial answers for near misses. The grader already returns the reason, and the gap report will show which near misses come up most.

### Limits of this evaluation

- **Small set:** with 0 false answers in 11 questions, the true rate could still be as high as about 24% (95% upper bound). The next version should use more questions, taken from real employee wording.
- **Same author:** the questions and the knowledge base were written together, so real questions will be messier.
- **What is measured:** the escalation decision and retrieval, not the wording of the final reply. The answering prompt (Layer 3b) is a further check that these numbers don't include.
- **One grader model:** Claude is supported but was not measured here.

**Bonus — LangSmith:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. Every LangChain/Claude call, tool call and grader decision is then traced with no code changes. For Ragas or DeepEval, export `(question, answer, contexts)` triples from `/chat` and score *faithfulness* and *answer relevancy*.

---

## Step 13 — Run it and demo script

```bash
cp .env.example .env              # fill in keys
python -m app.kb.ingest           # build Chroma index
pytest -q                         # offline unit tests
python -m eval.run_eval           # escalation/retrieval eval
uvicorn app.main:app --reload     # start API + UI
# open http://localhost:8000      (Swagger docs at /docs)
```

### Demo script (covers every rubric path)

| # | User says | Expected behaviour |
|---|---|---|
| 1 | "How do I reset my password?" | Answers with steps and cites **[IT-001]**. |
| 2 | "How long do I have to submit an expense?" | "30 days… not reimbursed after 90 days" **[HR-007]**. |
| 3 | "Can I get a Linux laptop?" | **"I don't know — that isn't covered…"** and offers a ticket (near-miss caught by the grader). |
| 4 | "Yes please, I'm carol@acme.example, I need Ubuntu for ML work" | Agent drafts the ticket and a **confirmation card** appears. |
| 5 | Click **Confirm & submit** | "✅ Ticket SD-1004 (or GitHub #N) created" with a link. |
| 6 | "What's the canteen menu?" | Says it doesn't know (blocked by the threshold). |
| 7 | "Check my tickets, alice@acme.example" | Lists **SD-1001** and **SD-1002** and asks which one. |
| 8 | "The VPN one" | Status *In Progress* plus the comment from IT Support (Ravi). |
| 9 | "Status of SD-1003 for alice@acme.example" | "No ticket found", because SD-1003 belongs to Bob (ownership check). |

---

## Rubric mapping

### How this maps to the brief

| Requirement | Where it's covered |
|---|---|
| 30–50 entry KB, realistic | `data/knowledge_base.json`: 40 entries with concrete policies |
| Dense / BM25 / hybrid | `app/rag/retriever.py`: all three, switchable via `SEARCH_MODE` |
| Grounded answers and honest "I don't know" | Escalation policy plus the prompt rules; chunk citations |
| Deliberate KB gaps, testable | Gap table in Step 3, 11 negative cases in `eval/test_cases.json` |
| Ticket creation (write) with HITL | `draft_ticket` tool → confirmation card → `/tickets/confirm` (enforced in code) |
| Returns ticket ID / link | `resolve_pending_ticket` reply |
| Status lookup (read) with disambiguation | `lookup_tickets` and `get_ticket_details`; seeded multi-ticket user |
| External ticketing API | GitHub Issues (fine-grained PAT); mock fallback for partial credit |
| Evaluation (bonus) | `eval/run_eval.py` ablations and LangSmith tracing |

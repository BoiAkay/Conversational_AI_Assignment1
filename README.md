# ServiceMate

Tool-using conversational agent with memory for a pet grooming centre. BITS WILP AIMLCZG521
Conversational AI, Assignment 1, group 133, variant V26, special challenge 1: the whole prompt plus
the reply must stay within 3,000 tokens on every model call.

The assistant answers price and slot questions, books, cancels and reschedules visits, remembers
preferences only with the customer's consent, and forgets on request. A change is only made after an
explicit yes, and success is only claimed after reading the data back.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt

.venv/bin/python -m pytest -q                       # unit, contract and integration tests, no network
PYTHONPATH=src .venv/bin/python -m servicemate demo # scripted offline demo, exit code 0
```

`make setup`, `make test`, `make lint` and `make demo` do the same. After `pip install -e .` the
`PYTHONPATH=src` prefix is not needed.

The demo books Bruno's full groom for Saturday 12 December 2026 (the simulated today is Monday 7
December), shows the confirmation question, answers yes, and prints how many model calls and tokens
were used.

## Try the real model

The tool database and the real tools (M2) are done. The state store, the memory store and the log writer
(M3 and M4) are wired in `app/bootstrap.py` when they land. Until then the real model can be tried with the
real SQLite tools, or with fake tools:

```bash
cp .env.example .env          # then edit: SERVICEMATE_LLM_BASE_URL, SERVICEMATE_LLM_MODEL, SERVICEMATE_LLM_API_KEY
.venv/bin/python -m pip install -e .
python -m servicemate smoke   # about ten small calls: connection, tokens, JSON steps, one booking
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --db data/grooming.db
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --fake-backend --agent baseline
```

`--db FILE` uses the SQLite tools; the file is created and filled with the synthetic seed data when it does
not exist (delete it to start again). `--fake-backend` uses the in-memory fake tools. State, memory and log
stay in memory in both modes.
`smoke` prints a table of checks (connection and key, token usage, the 3,000-token cap, the JSON step
protocol, JSON mode, repeatability, rate-limit headers, and one booking through the agent with fake tools)
and the model calls of that booking with their tokens. It never prints the key, so the output can be
pasted into a chat or a report. Exit code 0 means no check failed; warnings are listed.

The experiments of Tasks 3(c) and 5(b) and the lifecycle table of Task 1(d) use the same setup:

```bash
python -m servicemate experiment compare    # ReAct against the plan-then-execute baseline, 3 repeats
python -m servicemate experiment optimise   # fast path and tool pruning, off and on
python -m servicemate trace --log logs/final_run.jsonl   # one request as Step | Output | tokens
```

Each experiment runs scripted conversations (booking, a slot taken by someone else, a read tool that
times out, cancel, reschedule, a missing detail, refusals) on a fresh fake database and checks the end
state. It prints success, model calls, tokens, seconds, false success claims and the monthly cost of
Task 5(c) per variant; `--csv FILE` keeps every run. `trace` reads a JSON-lines log in the format of
contract C3 and prints the numbers of one request by script.

`.env` is git-ignored; never commit a real key. For a local model server (Ollama, llama.cpp server,
vLLM) set `llm.provider: local` in `configs/settings.yaml` and `SERVICEMATE_LOCAL_MODEL` in `.env`.
Local models are slow on a CPU: also set `llm.timeout_s: 300` and `llm.max_retries: 0`.

Test customers in the database: `C-101` Anita Rao (Bruno the beagle, Luna the cat) and `C-102` Vikram Shah
(Max the labrador, Coco the unvaccinated poodle). Slots exist Monday to Saturday, 09:00 to 16:00, with the
groomers Asha and Ravi. The rules and the data are in `docs/business_rules.md`.

## Local models

`configs/models.yaml` lists four Q4_K_M GGUF models with their sizes and sha256. The downloader resumes after
a break and refuses a file whose checksum does not match; `docs/local_model_runbook.md` explains how to serve
one with the llama.cpp server on the lab machine and what to record for the run manifest.

```bash
python -m servicemate models list
python -m servicemate models download llama-3.2-3b-instruct --dest models
python -m servicemate models verify llama-3.2-3b-instruct --dest models
```

## Test cases

The test plan (roadmap, Appendix A) is stored as data in `tests/cases/`, one YAML file per category, with gold
labels per turn and the expected end state of the database. Categories D (8 cases) and E (5 cases) are in; A,
B, C belong to M4 and F, G to M3. `cases run` plays them against the real SQLite tools: offline with the
scripted model replies (this is what CI does), or with `--live` and a real model.

```bash
python -m servicemate cases list
python -m servicemate cases run                  # all cases, scripted, no network
python -m servicemate cases run --category E --dev
python -m servicemate cases run --live           # the real model of configs/settings.yaml and .env
```

A case passes when every turn matches its gold labels (tools called, tool error codes, state, words in the
reply) and the database equals the expected end state without duplicates. The format is described at the top
of `src/servicemate/eval/cases.py`.

## How a turn works

```mermaid
flowchart TD
    U["customer message"] --> L["load state and memory"]
    L --> E{"pending write expired?"}
    E -- yes --> X["mark expired, report once"]
    E -- no --> R["intent router: rules, no model"]
    X --> R
    R -- refuse --> T1["templated refusal, 0 model calls"]
    R -- workflow --> T2["hours, prices, own bookings and pets, memory read, forget, small talk"]
    R -- confirm --> C["yes: execute with token, read back. no: drop. unclear: ask again"]
    R -- consent --> M["yes: save the fact. no: discard"]
    R -- tool or agent --> A["ReAct agent or plan-then-execute baseline"]
    A --> P["pending confirmation or answer"]
    T1 --> V["claim verifier hook"]
    T2 --> V
    C --> V
    M --> V
    P --> V
    V --> S["save state, log turn_end"]
```

| Route | Used for | Model calls |
|---|---|---|
| `refuse` | medical advice, other customers' data, prompt extraction, payments, off topic | 0 |
| `workflow` | opening hours and prices, "my bookings", "my pets", "what do you remember", "forget ...", greetings | 0 |
| `confirm` | yes or no to a pending booking, cancellation or change | 0 |
| `consent` | yes or no to "shall I remember ...?" | 0 |
| `tool` | availability questions (one read tool, at most 3 steps) | 1 to 3 |
| `agent` | booking, cancelling, rescheduling and anything unclear | up to 6 steps |

## Layout

```
configs/settings.yaml      budget, model, agent and confirmation settings (secrets only as variable names)
configs/models.yaml        local GGUF models with size and sha256
docs/contracts.md          the five interface contracts C1 to C5
docs/decisions.md          dated decisions and assumptions
docs/architecture.md       architecture figure (Task 1(b)) and pattern table (Task 1(c))
docs/business_rules.md     prices, hours, rules, error codes, seed data
docs/local_model_runbook.md  serving a local model with llama.cpp in the lab
src/servicemate/
  llm/                     OpenAI-compatible client (hosted and local), token counters, result types
  db/                      SQLite schema, repository functions, deterministic seed data (M2)
  tools/registry.py        C1: tool specs, result and error types, two-phase write contract
  tools/grooming.py        the real C1 implementation on SQLite (M2)
  tools/confirm.py         confirmation tokens and pending actions; idempotency.py: no double writes
  tools/faults.py          FaultInjector: seeded failures, lost replies, simulated crashes
  models.py                local model catalog, resumable downloader with checksum check
  eval/                    test cases as data (cases.py) and the runner that plays them (runner.py)
  memory/store.py          C2: memory contract
  observability/logger.py  C3: log event contract, list logger for tests
  core/state.py            C4: conversation state, state machine, pending action, scrubbing
  core/router.py           intent router
  core/workflows.py        fixed code paths, refusals, forget planning
  core/manager.py          conversation manager: one turn end to end, confirmation, consent, forget
  core/prompt.py           prompt packing under the token budget (temporary builder)
  agent/                   ReAct agent, plan-then-execute baseline, step parsing, error adaptation
  checks/verifier.py       claim verifier hook
  app/bootstrap.py         wiring: real, development (real or fake tools) and offline (all fakes)
  testing/fakes.py         scripted model, in-memory tools, memory and state
  config.py, clock.py, demo.py, smoke.py, experiments.py, trace.py, __main__.py
tests/                     unit, contract and integration tests
tests/cases/               the test plan as YAML (categories D and E so far)
```

## Who owns what

| Member | Area | In this repository |
|---|---|---|
| M1 | Agent core and integration lead | `llm/`, `core/manager.py`, `core/router.py`, `core/workflows.py`, `agent/`, `app/`, repo, CI, contracts, fakes |
| M2 | Tools and database | done: `db/`, `tools/grooming.py` (real C1), `tools/confirm.py`, `tools/idempotency.py`, `tools/faults.py`, `models.py`, `eval/`, cases D and E, local model runbook |
| M3 | State, memory and budget | real `StateStore` and `MemoryStore` behind C4 and C2, the context budget manager behind `PromptBuilder` |
| M4 | Observability, checks and evaluation | JSON-lines logger behind C3, the claim verifier and validators, evaluation runs and metrics, user interface |

A member's module is integrated when the contract tests in `tests/contract/` pass for it (add it to the
`params` of the fixture) and `build_app` can be called with it.

## Settings and environment

`configs/settings.yaml` holds the numbers (context limit 3,000, reply reserve 400, safety margin 100,
memory budget 300 tokens, agent step limit 6, confirmation expiry 10 minutes). Unknown keys are
rejected. The two optimisations (`optimisations.fast_path` and `optimisations.tool_pruning`, both on)
can be switched off for the before/after experiment. Variables, names set in the YAML:

| Variable | Meaning |
|---|---|
| `SERVICEMATE_LLM_BASE_URL`, `SERVICEMATE_LLM_MODEL`, `SERVICEMATE_LLM_API_KEY` | hosted OpenAI-compatible endpoint |
| `SERVICEMATE_LOCAL_BASE_URL`, `SERVICEMATE_LOCAL_MODEL` | local model server |
| `SERVICEMATE_CONFIRM_SECRET` | signs the confirmation tokens (tool layer) |
| `SERVICEMATE_LOG_SALT` | salt for the customer hash in the log (log writer) |

## Reproducibility

* Temperature 0 and, where the provider supports it, a fixed `llm.seed` (set it in the YAML); the exact
  model id and the provider-reported token usage are logged on every call.
* The simulated date is an argument (`--session-date`), so a run does not depend on the real day.
* The final run should record the package versions (`pip freeze`) next to its log.
* All tests use a scripted model and run without a network; results to be reported must be reproduced
  in Prayogshala.

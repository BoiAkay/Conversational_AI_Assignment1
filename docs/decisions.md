# Decisions and assumptions

Dated, so the report can quote them. "Assumption" means we chose it without an outside confirmation.

## Confirmed by the coordinator (reported by the team on 2026-12-05)

| Topic | Decision |
|---|---|
| Deadline | Friday 11 December 2026 |
| Simulated dates | Accepted: the session date is given with `--session-date` (simulated today) |
| Lab | Prayogshala supports calling a model API |
| Still open | Faculty user names, LMS upload size limit, the four BITS ids (parked); whether authoring may happen outside the lab (question not yet answered) |

## Architecture

| # | Decision | Why |
|---|---|---|
| D1 | One JSON object per model step (`thought`, then `action` or `final`) in plain text, not the provider's native function calling | Works the same for every hosted and local model, one parser, a deterministic repair for fences and trailing commas, easy to script in tests |
| D2 | Model client on the Python standard library (`urllib`), OpenAI-compatible, transport injectable | No SDK to install in the lab, the same code for hosted and local servers, tests run without a network |
| D3 | The intent router is rule based | Refusals, prices, hours and memory questions cost zero model tokens, are testable, and cannot be talked out of a refusal; mixed messages go to the agent |
| D4 | Writes are proposed by the agent and executed by the conversation manager | The model never holds the confirmation token and can never claim a change that no tool made; see contracts C1 |
| D5 | Only an explicit yes confirms; "ok", "sure", "maybe" are asked again; "yes, but make it 11" is a change of detail | Assumption A20: an ambiguous answer must never book |
| D6 | After a confirmed write the manager reads the data back before saying it is done | The reply is then evidence based; a failed read-back gives an honest "could not verify" |
| D7 | A message that is not an answer while a write is pending: a change or new request invalidates the proposal; a question or refusal keeps it and appends a reminder | Nothing runs on a stale proposal, and a side question does not lose the booking |
| D8 | An expired proposal is detected at the start of the next turn, reported once, and the state returns to idle | Expiry is measured with the simulated-date clock plus real elapsed time |
| D9 | Memory is saved only after a yes; the question is asked after the answer to the current request and never while a write waits; an unanswered question counts as no | Consent first, and the two yes/no questions never compete |
| D10 | Forgetting removes the fact from the store and from every saved session of the customer (transcript lines, rolling summary, slots, proposals); the forget turn is stored as a placeholder; past bookings stay as business records | The value must not survive in a derived copy; the reply says what stays |
| D11 | `ClaimVerifier` is a hook with a pass-through default | M4's false-success-claim experiment compares with and without it |
| D12 | `SimplePromptBuilder` is a temporary builder with a reduced cut order | M3's budget manager replaces it behind the same `PromptBuilder` interface |
| D13 | Token accounting: provider-reported usage is the truth, a heuristic counter (3.5 characters per token) gives the pre-flight estimate, both are logged; every call is checked `prompt + 400 reply tokens <= 3000` | Challenge V26; the estimate error can be reported |
| D14 | Secrets only through environment variables (names in `configs/settings.yaml`, values in a git-ignored `.env`) | Nothing secret in git or in the report; `.env.example` has placeholders only |
| D15 | Fakes define the reference behaviour; contract tests run against the fakes today and against M2 and M3 later | Four people can work in parallel and integrate without surprises |
| D16 | The two optimisations of Task 5(b), the router fast path and per-intent tool pruning, are settings (`optimisations.*`), and the experiment switches them one at a time. With the fast path off, memory answers, forgetting and the "nothing to confirm" reply stay in code because the agent has no tool for them | A before and after table needs the same code with one change; the ablation must not remove a safety rule |

## Data, tools and reliability (M2)

| # | Decision | Why |
|---|---|---|
| T1 | SQLite through the standard `sqlite3` module, WAL mode, a 5-second busy timeout, one connection per process | No server in the lab; readers do not block the writer; a second process (restart tests) sees the same file |
| T2 | Every write runs in one `BEGIN IMMEDIATE` transaction, and the rules are checked again inside it | Two writers are serialised, so a slot cannot be taken between the check and the write |
| T3 | Constraints are the last line of defence: one active booking per slot and one per pet and day (partial unique indexes). A violation becomes `SLOT_TAKEN` or `ONE_BOOKING_PER_PET_DAY`, a busy database `DB_LOCKED` | Even a missed check cannot double book, and the customer gets an answer instead of a crash |
| T4 | A slot is one hourly start of one groomer; a visit occupies one slot whatever its length. The duration only decides whether the visit ends by 17:00 | A simple model for a synthetic centre (assumption A18); the large-dog rule still has a reason |
| T5 | The confirmation token is an HMAC of customer, tool, arguments and pending action id, valid 10 minutes on the injected clock; the key comes from `SERVICEMATE_CONFIRM_SECRET` | The model never holds it, and a token fits exactly one change by exactly one customer |
| T6 | The idempotency key is a hash of customer, tool, canonical arguments and token; the result is stored in the same transaction as the write. A repeat returns `already_done` with the stored result | A retry after a lost reply, a crash or a repeated yes cannot write twice, and still reports the true outcome |
| T7 | `FaultInjector` wraps any registry with three seeded fault kinds: before (the call fails), lost (the write commits, the reply is a timeout), crash (the write commits, then the process dies) | The failure and restart tests of Task 3(d) are repeatable |
| T8 | The seed data is deterministic (random seed 2026) and synthetic; the test customers C-101 and C-102 start without bookings | Every run starts from a known state; no personal data |
| T9 | Local models are four Q4_K_M GGUF files in `configs/models.yaml` with size and sha256; `python -m servicemate models` downloads them resumably and verifies the checksum, with the standard library only | The lab may be offline or interrupt a 5 GB download; a wrong file is never used |
| T10 | Test cases are YAML files, one per category, with gold labels and an expected database end state. `python -m servicemate cases run` plays them against the real SQLite tools, offline with scripted model replies or live with a model | The same cases serve CI and the experiments; a wrong expectation fails loudly |
| T11 | `build_dev_app(db_path=...)` and `chat --db FILE` use the real tools with in-memory state, memory and log | The team can try the real tools before M3 and M4 land |

## Engineering

| # | Decision |
|---|---|
| E1 | Code uses Python 3.9 compatible syntax (`from __future__ import annotations`, no `match`, no PEP 604 unions in runtime type aliases); CI runs 3.10 and 3.12; the suite was also run on 3.9, 3.11 and 3.12 in a local environment. The Python version of the lab is not yet confirmed (probe script pending) |
| E2 | Black (line length 100) and ruff (E, F, W, I, B, UP; E501 ignored because prompt and message texts are long) run in CI and in pre-commit |
| E3 | Commit messages use the prefixes `feat`, `fix`, `test`, `docs`, `chore`; `main` stays green |
| E4 | All files are ASCII so that they survive every editor and the lab |

## Known limits

* The state store, memory store and JSON-lines logger are the work of M3 and M4;
  until they land, `python -m servicemate chat --db data/grooming.db` runs the real model against
  the real tools with in-memory state, memory and log (`--fake-backend` uses fake tools too).
* Token numbers from the heuristic counter are estimates; the report must use the provider-reported
  usage from the final run.
* Test results must be reproduced in Prayogshala (screenshots of the final run) before submission.
* No model was run for the local model runbook: the speed on the lab machine and the lab's permissions
  are not known (see `docs/local_model_runbook.md`).

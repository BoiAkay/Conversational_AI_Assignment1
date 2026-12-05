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

## Engineering

| # | Decision |
|---|---|
| E1 | Code uses Python 3.9 compatible syntax (`from __future__ import annotations`, no `match`); CI runs 3.10 and 3.12; the suite was also run on 3.11 and 3.12 in a local environment. The Python version of the lab is not yet confirmed (probe script pending) |
| E2 | Black (line length 100) and ruff (E, F, W, I, B, UP; E501 ignored because prompt and message texts are long) run in CI and in pre-commit |
| E3 | Commit messages use the prefixes `feat`, `fix`, `test`, `docs`, `chore`; `main` stays green |
| E4 | All files are ASCII so that they survive every editor and the lab |

## Known limits of the M1 part

* The real tool registry, state store, memory store and JSON-lines logger are the other members' work;
  until they land, `python -m servicemate chat --fake-backend` runs the real model against the fakes.
* Token numbers from the heuristic counter are estimates; the report must use the provider-reported
  usage from the final run.
* Test results must be reproduced in Prayogshala (screenshots of the final run) before submission.

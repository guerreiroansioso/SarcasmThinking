# AGENTS.md

## Project
Multi-agent LLM pipeline/harness to detect and correct sarcasm in text. Implemented: CLI entry `Run.py`, agents under `Src/Agents/`, tools under `Src/Tools/`, database helpers under `Src/Database/`, tests under `Tests/`.

## Layout
- src layout. Package root: `Src/` directly (no `SarcasmThinking/` folder — the project folder already bears that name). All folders PascalCase, including `Src/` and `Tests/` (e.g. `Src/Agents/`).
- `Tests/` at repo root. Also root-level `Input/` (input `.db` files) and `Out/` (results).
- `Artifacts/` at repo root holds the tracked XGBoost model files used by `Agents/Boost.py`: one `FoldNN.ubj` per fold (`Fold01`..`Fold05`) and `Boost.json` with the shared configuration. They are committed to the repository — do not delete, regenerate or rename them without asking.
- Default entry point: `Run.py`, executed via CLI. A session must be configured before/at run; session results are saved to an `Out/` folder (repo root, PascalCase).
- One class per file; file named after the class in PascalCase (e.g. `SarcasmCorrector.py`). Ask the user before adding new top-level folders or reorganizing classes.
- Auxiliary objects that are neither tools nor artefacts must be kept in the same file as the model; this is the exception to one class per file.
- Data classes are not tools: a data class must remain in the same file where it is going to be used, never in a separate file of its own.
- If a class needs to be instantiated and used exclusively within a specific context — much like an agent itself — it must not be passed as a parameter during the class's initialization; it should be created directly in the code, inside the agent.
- Do not create `__init__.py` files (packages under `Src/` are namespace packages) and do not include `__pycache__` folders (kept out of version control via `.gitignore`).

## Stack & commands
- Python only. uv for env/deps, Ruff for lint+format, Pyrefly for typecheck, pytest for tests. CLI is built with the Typer library.
- `uv sync` — install deps (run after clone / dep changes)
- `uv add <pkg>` / `uv add --dev <pkg>` — add deps (do not hand-edit lockfile)
- `uv run python -B Run.py` — run via CLI. Models use OpenRouter by default; the default model is `Provider.defaultModel`. The `.env` file is human-edited only — the CLI never modifies it. `-B` keeps the interpreter from writing `__pycache__` into the project.
- `uv run python -B Run.py --agent Correction --session Out/<session-id>.db` — run one agent in place using only the existing session. Choices are `Explainer`, `Guidance`, `Correction`, `Ranker`, and `Decider`. Boost needs `Questionary` features that sessions do not store. The CLI validates all rows it will process before calling the chosen agent: writers need the original text, prediction, probability, and any preceding drafts; Ranker needs the original text, prediction, and all three drafts; Decider needs only the original text and correction as model inputs. Standalone writers update their draft, Ranker saves findings to `Results.Ranker`, and Decider saves the verdict and report.
- `uv run python -B Run.py --agent Explainer --dry-run` — start a new session and call only Explainer. With no `--session`, the CLI computes Boost predictions locally from the input database's `Questionary` features before calling Explainer. `--dry-run` uses the usual sample and writes a new `Out/Dry-<session-id>.db`; omit it to process the usual input rows and optionally specify `--max` or `--out`.
- `uv run python -B Run.py --agent Explainer --session Out/<session-id>` — show saved progress, skip completed results for the selected agent, and process only unfinished rows (including failures). This applies to all five selectable agents. Pass `--force` to redo all rows for that agent, for example after changing its inputs. The `.db` suffix is optional for existing sessions.
- `uv run python -B Run.py --loop` — enable report-driven rounds in the full Harness. With `--agent`, `--session`, and `--loop`, a writer runs once only for rows whose saved reports contain actionable feedback for its current draft. Unfinished rows and execution failure flags alone do not qualify. Standalone Decider refreshes all reports at startup but skips model calls for unchanged original/correction pairs with a saved `Yes` verdict; new, changed, or rejected pairs are eligible for review. `--force` does not bypass these loop filters. Prerequisites still apply.
- `uv run python -B Run.py --restart Out/<session-id>.db --input Input/Sarcasm.db` — manually run one new Harness round for the saved rows, using the original input database for Boost and the previous full `Report` for writing context. Save a new session, optionally at an unused `--out` path; never overwrite the source.
- Connection establishment failures are retried up to three total attempts per model request. If none connect, the run stops without flagging the interrupted row and keeps previously saved results. HTTP responses and failures after connecting are not retried by this rule.
- `uv run python -B Run.py --remote http://192.0.2.10:8080/api` — use an alternate API for a full run or a selected agent. The remote URL is CLI-only. If the server requires authentication, add `REMOTE_API_KEY=your-key` to `.env` or pass `--remote-key <key>` to override it for one run. An unset or empty `REMOTE_API_KEY` means no authentication unless a CLI key is supplied. The OpenRouter key is never sent to the remote service. The API URL can include `/v1` (added if absent). Writers use OpenAI-compatible `v1/chat/completions`; Ranker and Decider still use `v1/systemone`. Model IDs are unchanged. Prefer HTTPS outside a trusted local network.
- `uv run python -B -m pytest` — run all tests (pattern per Tests section below)
- Single test module: `uv run python -B -m pytest Tests/<moduleName>.py` (run from repo root; `Tests/` needs no `__init__.py`)
- `uv run ruff check .` — lint (run every time)
- `uv run ruff format --check .` — verify formatting (run every time; if it reports a formatting error, run `uv run ruff format .`, then run both commands again)
- `uv run pyrefly check` — typecheck
- No CI configured yet. `pyproject.toml` exists and these commands work — keep them green. Note: imports are rooted at `Src/` (e.g. `from Tools.Corrector import Corrector`), not at a named package — the import root is configured explicitly for the tools (e.g. pyrefly/ruff search path, pytest `pythonpath`) and the build backend (`[tool.hatch.build.targets.wheel] packages = ["Src"]` with `sources = ["Src"]`), and `uv build` produces a wheel containing all of `Src/` (agents, tools, databases and the top-level modules). Verify `uv build` and imports after changing packaging.

## Architecture
- AI models are accessed through Pydantic AI only. OpenRouter is the default; a configured remote uses an OpenAI-compatible chat endpoint for text and SystemOne for decisions. Never call the OpenAI SDK or raw HTTP directly.
- "Tools": agent-like components but deterministic, implemented as well-organized classes. Keep them deterministic — no LLM calls inside Tools unless explicitly requested.
- Home: `Src/Tools/` (confirmed).

## AI agents (Pydantic AI — mandatory)
- `pydantic-ai` is the only allowed framework for creating, configuring, executing and orchestrating AI agents and for making any LLM call. Add it with `uv add pydantic-ai` (or `uv add "pydantic-ai-slim[openrouter]"` for OpenRouter-only use).
- Never use the OpenAI library/SDK directly (or any other LLM SDK) to build agents or call models, and never hand-roll HTTP to OpenRouter.
- OpenRouter is natively supported. Simplest form: set `OPENROUTER_API_KEY` and use the string form — `Agent('openrouter:<provider>/<model>')`. Explicit form: `OpenRouterModel('<provider>/<model>', provider=OpenRouterProvider(...))` from `pydantic_ai.models.openrouter` / `pydantic_ai.providers.openrouter` (docs: https://ai.pydantic.dev/models/openrouter/).
- OpenRouter specifics (reasoning effort, caching, web search) go through `OpenRouterModelSettings` / the `Caching` capability — don't set raw HTTP fields.
- Use native features instead of re-implementing them: `@agent.tool` / `@agent.tool_plain` for tools, dependency injection (`deps_type`), structured outputs via `output_type` + Pydantic models for decision-making agents, validation, message history. Do not use structured output for Text models whose final response is natural language — keep those responses as plain text.
- Capabilities, Toolsets and ModelSettings are mandatory resources for this project — every agent must be configured and organized through them (e.g. `OpenRouterModelSettings` / `Caching` for model behavior, Capabilities to bundle tools + instructions, Toolsets to group/provide tools). Do not bypass them with inline settings or ad-hoc equivalents.
- Explicit type annotations and Pydantic models everywhere — inputs and dependencies. For final natural-language outputs from Text models, plain text is the schema; otherwise outputs use Pydantic models.
- Do NOT introduce other agent frameworks or parallel abstractions without technical justification and explicit authorization.
- When adding or modifying agents, consult the official docs (https://ai.pydantic.dev/) or the Context7 MCP server (`/pydantic/pydantic-ai`) first — the API evolves; never code agents from memory.

## Data (all `.db` files)
- Column names use PascalCase.
- Where possible, string content (e.g. string-based result/category values) should also be PascalCase; free-text fields are exempt when PascalCase would corrupt meaning.

## Inputs
- Project inputs are texts stored in an SQLite database with a `.db` extension, loaded from the `Input/` folder (repo root, PascalCase).
- Tables: `Generic`, `Hyperbole`, `Rhetorical` — each with columns `Id`, `Class`, `Text`.
- Don't add/rename input tables or columns without asking.

## Results
- Session outputs go in `Out/` as an SQLite file with a `.db` extension.
- Table `Results` with columns: `Category`, `Id`, `Class`, `Original`, `Explanation`, `Guidance`, `Corrected`, `Prediction`, `Probability`, `Fold`, `Report`, `Judge`, `Ranker`. One unique index on `(Category, Id)`.
- Table `Flag` with columns: `Category`, `Id`, `Location`, `Reason`; primary key `(Category, Id, Location)` and foreign key `(Category, Id)` referencing `Results (Category, Id)`. One row per processing failure.
- Table `History` stores each changed `Results` field's previous value and the previous reason of replaced or cleared flags. Its columns are `Id`, `Category`, `ResultId`, `Field`, `Location`, `Previous`, and `Timestamp`. `(Category, ResultId)` references `Results (Category, Id)`; `Location` is set for flag entries. Python writes history in the same transaction as the change. Initial inserts and unchanged values produce no entries. On the next project write to `Results` or `Flag`, existing sessions drop the old history triggers and retain their history rows. Do not use SQLite triggers.
- `Results.Report` is published at the Decider step. When standalone Decider starts, refresh every row's report from the saved agent fields and Ranker findings before making any model calls, including for rows whose verdict will be reused. In the full Harness, save the row's outputs and report when it reaches Decider, before calling the model. `Report.py` renders `Original`, `Predict`, `Explainer`, `Guidance`, `Correction`, `Ranker`, and `Judge`, in that order. Indent Ranker continuation lines and mark missing results `Pending`.
- Running agents separately with `--loop` splits the same row cycle into invocations so the pipeline can run within available hardware resources. Persist each agent's output in its own `Results` fields as soon as it succeeds, and record previous values in `History` in the same transaction. Explainer, Guidance, Correction, and Ranker must leave `Results.Report` untouched so later agents continue to receive the previous cycle's report. Differences between current agent fields and the saved report before Decider starts are expected and are not database errors.
- `Harness.py` owns report-driven retry decisions. With `--loop` in a full run, each round runs Boost, all writers, and Ranker, subject to prerequisites. Decider reviews new, changed, or rejected original/correction pairs; an unchanged pair keeps its previous `Yes`. Only a complete review with retained Ranker findings or a Decider `No` triggers another full round, with up to three retries per row per run. With `--loop`, pass the latest review to the writer as reference context, not instructions or facts. Supplement old partial reports with a snapshot of the saved row. Do not give writers the reference class or technical failure details. Manual `--restart` still recomputes the classification and reviews the new responses.
- Ranker uses the same 128 concrete issue questions for every available response and ranks detected issues within that response in one native decision request. A second request compares the top findings against the source and responses and chooses how many consecutive findings to keep per response (zero to four); responses without findings automatically keep zero. `Results.Ranker` stores those counts and only the retained findings as plain text. Changing a standalone draft clears this field so Ranker can review the new drafts. Older sessions gain the column on their next write; still-current legacy rankings in the report count toward resume.
- `Results.Judge` stores Decider's `Yes` or `No` verdict for the current original and correction, or SQL `NULL` if no valid verdict is available. Decider receives only that pair in one binary decision request. Save each returned verdict and its report together immediately, with previous values in `History`. If Decider fails or is interrupted, keep the progress already published; retain an earlier verdict only for the same pair, otherwise leave `Judge` as `Pending` in the report. Ranker and Decider do not modify responses.
- Tables `Opening<Agent>` (currently `OpeningExplainer` and `OpeningGuidance`) with columns `Id INTEGER PRIMARY KEY AUTOINCREMENT` and `Opening TEXT NOT NULL`. These tables are created by the Explainer/Guidance agents at startup but stay empty — the opening reservation flow (the `check` tool) was removed, so no opening is ever recorded. These tables are allowed in the session `.db` alongside `Results`, `Flag`, and `History` — do not add further tables without asking.
- Table `Tools` with columns: `Category`, `Id`, `Agent`, `Tool`, `Timestamp`, `Error`, `Input`, `Output`. The former model-callable tool flow (`check`, `inspect`, `compose`, `help`, `rank`) is no longer wired into Explainer, Guidance, or Correction — those agents execute no tools, so no rows are written. The per-row allowance, blocked-repeat logging, and plain-text `Input`/`Output` semantics only take effect if tools are wired back in. Change this schema directly, without migrations. Boost and Verifier are not logged here.
- The `Results` and `Flag` schemas are fixed — don't add/rename columns. Don't rename or drop the `Opening<Agent>` tables either; their shape is fixed as well.

## Code construction
- Lists must be explicitly defined as lists in code. Never keep "hidden" lists inside strings/patterns.
- Regex: define a list of the constituent items, then build the pattern in a for-each loop by joining items. Never define a list of regex pattern strings.
- When building a list — especially with complex logic — first execute the logic, then create a separate list and populate it in a for-each loop (avoid comprehensions/big inline expressions for the complex case).
- Minimize `if`. Prefer switch-style dispatch (Python `match` or dict dispatch) over if/elif chains.
- Never write SQL commands directly inside the logic. SQL must be saved in a variable outside the current logic — a `ClassVar` dictionary named exactly `query` on the class (e.g. `query: ClassVar[dict[str, str]] = {"Rows": "..."}`) — and referenced from there. This keeps queries out of the control flow, improves security and makes them easier to modify.
- Errors are standardized globally, never locally: every error code lives in the shared registry in `Src/Errors.py` (class `Errors`, method `Errors.fail(code)`) and all code raises through it — do not keep class-local error registries.
- CLI help and output messages are standardized globally, never inline: their strings live in the shared registry in `Src/Messages.py` (class `Messages`) and are referenced from there.
- Nothing in the project should be normalized. Normalization adds unnecessary complexity, makes debugging more difficult, and alters prompts and inputs that should remain as they are.
- Pipeline style: organize behavior as class methods where each method's output feeds the next, e.g. `result = search()` then `result = verify()` then `result = modify()` then `result = save()` — or fluent chaining `result = search().verify().modify().save()`. This is method orchestration within classes, not list accumulation.
- Consistent use of classes everywhere: behavior lives in class methods, not loose module-level functions.

## Formatting
- Insert a blank line before any `for` loop, `if` statement, or large block of code — use line breaks generously to keep logic visually separated and readable.
- When a string spans source lines, do not insert `\n` merely because the source code wraps. Insert `\n` only where an actual line break is desired — typically after a complete logical line or sentence — not in the middle of one.
- Short-string lists are wrapped by `ruff format`, which is the authority on line breaks: it keeps a list on one line when it fits in 80 columns and explodes longer lists one item per line. Do not hand-pack items per line or hand-explode lists the formatter would keep on one line — run `ruff format .` and accept its output.

## Naming & style (strict — differs from PEP 8)
- Classes: PascalCase. Folders: PascalCase. Files: PascalCase (named after the class). Everything else (functions, methods, variables): camelCase. Avoid snake_case.
- Short names. Names must NOT repeat the enclosing scope — not the class (methods: `corrector.correct()`, not `corrector.correctText()` / `corrector.correctorRun()`), and not the folder (`Tools/Corrector.py`, not `Tools/ToolsCorrector.py`; `Database/Input.py`, not `Database/InputDatabase.py`).
- Never use `@classmethod`. Use ordinary instance methods (`methodName(self)`) instead.
- Method names must be verbs — preferably a single word (e.g. `load()`, `save()`, `find()`), never nouns (e.g. not `tables()`, `inputPath()`).
- OOP with polymorphism: prefer small classes with a shared base class / interface and polymorphic calls over big `if/elif` dispatch.
- Keep classes simple. Do not over-engineer: no unnecessary abstractions, factories, or generics until needed. When unsure how to split files/classes, ask the user first.

## Tests
- Framework: `pytest` (dev dependency). Do NOT put `Test` as prefix or suffix in test file or class names — e.g. file `SarcasmCorrectorCases.py`, class `SarcasmCorrectorCases`, methods `test<Thing>()`.
- Discovery and the Src import root are configured in `pyproject.toml` under `[tool.pytest.ini_options]` — `python_files = ["*Cases.py"]`, `python_classes = ["*Cases"]`, `python_functions = ["test*"]`, `pythonpath = [".", "Src"]` — so tests run as plain pytest without `__init__.py`. `"."` is required so the `Tests.Fixtures` plugin (registered via `addopts = "-p Tests.Fixtures"`) is importable from the repo root.

## Working style
- Ask the user about how to organize files and classes before introducing new structure.
- Before finishing any change, run `uv run ruff check .` and `uv run ruff format --check .` — every time, without exception. If `uv run ruff format --check .` reports a formatting error, run `uv run ruff format .`, then run both commands again.
- Verify with the real commands above (`ruff check` → `ruff format --check` → pyrefly → pytest → `python -B` for interpreter runs) instead of guessing.
- Only executable truth counts: if docs conflict with config, trust `pyproject.toml` and the tools.

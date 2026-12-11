# SarcasmThinking: Multi-Agent LLM Pipeline for Sarcasm Detection and Correction

## Overview

**SarcasmThinking** is an advanced multi-agent LLM pipeline designed to detect, analyze, explain, guide, correct, rank, and evaluate sarcasm in natural language text. The system leverages a sophisticated architecture combining machine learning models with intelligent AI agents powered by Pydantic AI framework.

### Purpose
The primary goal of SarcasmThinking is to:
- **Detect** sarcastic statements in text with high accuracy
- **Explain** the reasoning behind sarcasm detection decisions
- **Guide** users through understanding nuanced sarcasm patterns
- **Correct** identified sarcasm by generating improved alternatives
- **Rank** multiple correction options based on effectiveness
- **Evaluate** corrections against original intent using decision models

## Architecture

### Core Components

```
SarcasmThinking/
├── Run.py                          # CLI entry point (Typer-based)
├── Src/
│   ├── Agents/                     # Pydantic AI agents
│   │   ├── Explainer.py            # Sarcasm explanation agent
│   │   ├── Guidance.py             # User guidance agent
│   │   ├── Correction.py           # Text correction agent
│   │   ├── Ranker.py               # Draft ranking agent
│   │   ├── Decider.py              # Decision-making agent
│   │   └── Boost.py                # XGBoost prediction agent
│   ├── Tools/                      # Deterministic tool classes
│   │   ├── Corrector.py            # Text correction utilities
│   │   ├── Inspector.py            # Content inspection tools
│   │   ├── Examples.py             # Example generation
│   │   └── Coach.py                # Coaching assistance
│   ├── Database/                   # SQLite database helpers
│   │   ├── Input.py                # Input data loader
│   │   └── Output.py               # Results writer
│   ├── Errors.py                   # Global error registry
│   ├── Harness.py                  # Pipeline orchestration and report
│   └── Messages.py                 # Standardized CLI messages
├── Artifacts/                      # Tracked ML models
│   ├── Fold01.ubj ... Fold05.ubj   # XGBoost model folds
│   └── Boost.json                  # Model configuration
├── Input/                          # Input .db files (PascalCase)
├── Out/                            # Session outputs (.db files)
└── Tests/                          # Pytest test cases (*Cases.py pattern)
```

### Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Framework** | Python 3.x | Primary programming language |
| **Package Manager** | uv | Dependency management and environment isolation |
| **CLI Framework** | Typer | Command-line interface with type hints |
| **AI Orchestration** | Pydantic AI | Multi-agent framework for LLM coordination |
| **LLM Provider** | OpenRouter (default) | Access to diverse language models |
| **Machine Learning** | XGBoost | Sarcasm detection predictions |
| **Database** | SQLite | Input/output data persistence |
| **Testing** | pytest | Test discovery and execution |
| **Linting/Formatting** | Ruff | Code quality enforcement |
| **Type Checking** | Pyrefly | Static type verification |

## Agent System

All agents are implemented using the **Pydantic AI framework**, ensuring consistent orchestration, validation, and message history management.

### Agent Overview

1. **Explainer Agent** (`Src/Agents/Explainer.py`)
   - Analyzes detected sarcasm and provides detailed explanations
   - Uses reasoning models to justify detection decisions
   - Outputs human-readable analysis of sarcastic elements

2. **Guidance Agent** (`Src/Agents/Guidance.py`)
   - Offers contextual guidance for understanding sarcasm patterns
   - Provides educational insights about language nuances
   - Helps users recognize similar patterns in future text

3. **Correction Agent** (`Src/Agents/Correction.py`)
   - Generates alternative phrasings to remove or modify sarcasm
   - Maintains original intent while adjusting tone
   - Produces multiple correction options for review

4. **Ranker Agent** (`Src/Agents/Ranker.py`)
   - Uses the same 128 concrete questions for each available explanation,
     guidance, and correction, without using the classification as a criterion
   - In one System One request, checks which problems are present and compares
     their priority for each draft separately
   - A second System One decision checks the top four findings per draft
     against the original and drafts, keeping zero to four consecutive
     findings without reordering or skipping
   - Returns each response's count and only its retained findings for `Report`

5. **Decider Agent** (`Src/Agents/Decider.py`)
   - Receives only the original and the correction
   - Asks one binary question and records `Yes` or `No` in `Judge`
   - Does not write advice or use the Boost classification or Ranker output

6. **Boost Agent** (`Src/Agents/Boost.py`)
   - Leverages XGBoost models for prediction scoring
   - Uses 5-fold cross-validation architecture
   - Provides probability scores for detection confidence

### Agent Configuration Pattern

```python
from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

# Simple form (recommended)
agent = Agent("openrouter:<provider>/<model>")

# Explicit form with settings
model = OpenRouterModel("<provider>/<model>", provider=OpenRouterProvider(...))
settings = OpenRouterModelSettings(...)
agent = Agent(model, capabilities=..., toolsets=...)
```

## Database Schema

### Input Database (Input/*.db)

| Table | Columns | Description |
|-------|---------|-------------|
| Generic | Id, Class, Text | General text input |
| Hyperbole | Id, Class, Text | Hyperbolic statement inputs |
| Rhetorical | Id, Class, Text | Rhetorical question inputs |

### Output Database (Out/*.db)

`Results.Report` is published at the Decider step: `Original`, `Predict`,
`Explainer`, `Guidance`, `Correction`, `Ranker`, and `Judge`. Standalone
Decider refreshes all reports from saved outputs before making model calls.
The full Harness saves each row's report when it reaches Decider. Each verdict
is saved with its report as soon as it returns. Missing results are marked
`Pending`, and a failed or interrupted Decider leaves the published progress
in place. Processing failures are stored in `Flag`.

### Restart the Harness manually

```bash
uv run python -B Run.py --restart Out/previous.db --input Input/Sarcasm.db --out Out/next.db
```

This starts exactly one new round for the rows saved in the previous session.
Use the original input database so Boost can recompute the predictions. Each
writing agent receives the relevant part of its prior report as context, and
the new outputs are reviewed and saved with a new report. The previous session
is unchanged. Omit `--out` to let the CLI choose a new session path.

| Table | Columns | Description |
|-------|---------|-------------|
| Results | Category, Id, Class, Original, Explanation, Guidance, Corrected, Prediction, Probability, Fold, Report, Judge, Ranker | Main processing results |
| Flag | Category, Id, Location, Reason | Processing failures and errors |
| OpeningExplainer | Id, Opening | Explainer agent startup marker (empty) |
| OpeningGuidance | Id, Opening | Guidance agent startup marker (empty) |
| Tools | Category, Id, Agent, Tool, Timestamp, Error, Input, Output | Tool execution logs (currently empty) |

## CLI Usage

### Installation and Setup

```bash
# Install dependencies
uv sync

# Add new packages (production)
uv add <package>

# Add dev dependencies
uv add --dev <package>
```

### Running the Pipeline

#### Full Run with Remote API
```bash
uv run python -B Run.py --remote http://192.0.2.10:8080/api
```

#### Single Agent Execution
```bash
# Correction agent only
uv run python -B Run.py --agent Correction --session Out/session-id.db

# Explainer with dry-run (local Boost predictions)
uv run python -B Run.py --agent Explainer --dry-run

# Resume unfinished rows and show saved progress
uv run python -B Run.py --agent Explainer --session Out/session-id.db

# Redo every row for the selected agent
uv run python -B Run.py --agent Guidance --session Out/session-id.db --force
```

All five agents skip rows with their own completed output when resuming.
With `--agent Decider --session Out/session-id.db --loop`, Decider reviews
rejected, changed, or unjudged original/correction pairs. An unchanged pair with
a saved `Yes` verdict is skipped even with `--force`. Full Harness retries also
reuse `Yes` while the pair stays unchanged.

#### Environment Configuration
- Set `OPENROUTER_API_KEY` in `.env` file (human-edited only)
- For remote APIs: Add `REMOTE_API_KEY=your-key` to `.env` or use `--remote-key <key>` CLI flag
- Remote URL can include `/v1` prefix if needed

### Testing

```bash
# Run all tests
uv run python -B -m pytest

# Single test module
uv run python -B -m pytest Tests/<ModuleName>.py

# Linting and formatting
uv run ruff check .
uv run ruff format --check .

# Type checking
uv run pyrefly check
```

## Project Conventions

### Naming Standards

- **Classes, Folders, Files**: PascalCase (e.g., `SarcasmCorrector`, `Src/Agents/Explainer.py`)
- **Functions, Methods, Variables**: camelCase (e.g., `correct_text()`, not `correctText()` or `correctTextRun()`)
- **Short Names**: Avoid repeating enclosing scope (e.g., `corrector.correct()`, not `corrector.correctText()`)

### Code Structure Rules

1. **One class per file** - File named after the class in PascalCase
2. **No `__init__.py` files** - Namespace packages under `Src/`
3. **SQL queries in ClassVar dictionaries** - Never inline SQL
4. **Global error registry** - All errors through `Src/Errors.py`
5. **Standardized messages** - All CLI messages from `Src/Messages.py`
6. **No normalization** - Preserve data exactly as-is
7. **Pipeline style** - Method orchestration: `search().verify().modify().save()`

### Testing Conventions

- Test files: `*Cases.py` pattern (e.g., `SarcasmCorrectorCases.py`)
- Test classes: `*Cases` (no prefix/suffix)
- Test methods: `test*` pattern
- Discovery configured in `pyproject.toml`:
  ```toml
  [tool.pytest.ini_options]
  python_files = ["*Cases.py"]
  python_classes = ["*Cases"]
  python_functions = ["test*"]
  pythonpath = [".", "Src"]
  ```

## Key Features

### 1. Multi-Agent Orchestration
- Each agent has specialized responsibilities
- Agents communicate through structured outputs and message history
- Dependencies injected via Pydantic AI's `deps_type` system

### 2. Machine Learning Integration
- XGBoost models for initial sarcasm detection scoring
- 5-fold cross-validation architecture with tracked artifacts
- Probability scores provide confidence metrics

### 3. Deterministic Tools
- Non-LLM components ensure reproducibility
- Classes like `Corrector`, `Inspector`, `Examples`, `Coach`
- No randomness in tool execution paths

### 4. Session Management
- SQLite-based state persistence across runs
- Progress tracking with `.db` files in `Out/` folder
- Resume capability for interrupted processing

### 5. Remote API Support
- Flexible remote endpoint configuration
- Authentication via environment variables or CLI flags
- OpenAI-compatible chat endpoints for writers
- SystemOne integration for Ranker and Decider

## Performance Considerations

- Connection failures retried up to 3 times per model request
- HTTP responses after connection not retried (per policy)
- Caching capabilities available through `OpenRouterModelSettings`
- Reasoning effort configurable via OpenRouter settings

## Security Practices

- **No normalization** - Preserves original data integrity
- **SQL in ClassVar** - Prevents injection, improves maintainability
- **Global error registry** - Consistent error handling
- **Standardized messages** - Predictable CLI output
- **Environment-based secrets** - API keys never exposed in code

## Future Enhancements

Potential areas for expansion:
1. Additional agent types (e.g., Verifier, Analyzer)
2. More sophisticated tool integration
3. Enhanced error recovery mechanisms
4. Batch processing optimizations
5. Visualization of detection results
6. Integration with external text analysis tools

---

**Project Status**: Active development  
**Last Updated**: November 2026  
**License**: See project repository for details  

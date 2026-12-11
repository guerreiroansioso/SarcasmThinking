"""Global CLI message registry."""

from typing import ClassVar


class Messages:
    help: ClassVar[dict[str, str]] = {
        "App": "Run the SarcasmThinking session.",
        "Input": "Input .db file. Defaults to the single .db in Input/.",
        "Max": "Maximum number of chunks. Currently limits rows per table.",
        "Out": "Output .db path. Defaults to Out/<session-id>.db.",
        "DryRun": (
            "Run sample rows per class table, "
            "and save Out/Dry-<session-id>.db. "
            "Ignores --max and --out."
        ),
        "Debug": ("Report each step performed on every row."),
        "Agent": (
            "Run only this agent. Explainer can start without --session "
            "and supports --dry-run when starting a new session."
        ),
        "AgentSession": (
            "Existing session path (.db optional). The selected agent "
            "resumes unfinished rows by default."
        ),
        "Restart": (
            "Run one new Harness round using reports from a previous session "
            "(.db optional). Requires the original input database."
        ),
        "Force": (
            "Redo all rows for the selected agent in this session, subject "
            "to --loop filters."
        ),
        "Loop": (
            "Repeat the full Harness for each row with complete review and "
            "retained findings or a Decider rejection, up to three retries. "
            "A selected writer in a saved session runs once per row with "
            "applicable feedback in the report. Decider skips unchanged "
            "original/correction pairs with a saved Yes verdict."
        ),
        "Remote": (
            "Alternate API URL (OpenAI-compatible chat; SystemOne for review)."
        ),
        "RemoteKey": "API key for --remote. Overrides REMOTE_API_KEY.",
    }
    output: ClassVar[dict[str, str]] = {
        "RemoteKeyOptions": (
            "Provide a nonempty API key without whitespace with --remote."
        ),
        "InputNotFound": "Input file not found: {path}",
        "SpecifyInput": (
            "Specify --input: Input/ must contain exactly "
            "one .db file when omitted."
        ),
        "Loaded": "Loaded {rows} row(s) from {path}.",
        "RowStart": (
            "Processing {index}/{total}: {Category} Id={Id} [{Class}]"
        ),
        "BoostDone": ("  Boost: {Prediction} p={Probability:.3f} Fold={Fold}"),
        "ExplainDone": "  Explanation complete.",
        "GuideDone": "  Guidance complete.",
        "CorrectDone": "  Correction complete.",
        "ReviewDone": "  Advisory review complete.",
        "Failed": "  {Location} failed: {Reason}",
        "Progress": "Processing rows",
        "Finished": "  Finished {Category} Id={Id} in {Elapsed:.2f}s",
        "Wrote": "Wrote {rows} row(s) to {path}",
        "Session": "Session: {sessionId}",
        "AgentOptions": (
            "Use --agent and --session together for reruns, without --input, "
            "--out, --max, or --dry-run. Only Explainer can start a new "
            "session with --agent."
        ),
        "AgentOutputExists": (
            "Output {path} already exists. Use a new --out path or pass "
            "--session to rerun Explainer."
        ),
        "AgentInputEmpty": "No rows were selected from {path}.",
        "AgentPredictionFailed": (
            "Could not prepare the Boost prediction for {Category} Id={Id}: "
            "{reason}. No rows were processed."
        ),
        "AgentSessionInvalid": "Cannot read session {path}: {reason}",
        "AgentSessionEmpty": "No result rows are stored in session {path}.",
        "RestartOptions": (
            "Use --restart without --agent, --session, --max, --dry-run, "
            "or --force."
        ),
        "RestartOutput": "Output {path} already exists. Use a new --out path.",
        "RestartInput": (
            "The input does not match the previous session for "
            "{Category} Id={Id}. Use the original input database."
        ),
        "RestartReport": (
            "{Category} Id={Id} has no full Harness report. "
            "Restart from a complete pipeline session."
        ),
        "AgentProgress": (
            "{agent} progress in {path}: {saved}/{total} complete, "
            "{failed} failed, {pending} not yet processed. "
            "{remaining} row(s) to process."
        ),
        "AgentComplete": "{agent} already complete. No rows processed.",
        "AgentRepeatProgress": (
            "{agent}: {selected}/{total} row(s) have "
            "actionable report feedback."
        ),
        "AgentDecisionProgress": (
            "{agent}: {selected}/{total} row(s) need a verdict for the "
            "current original and correction."
        ),
        "AgentRepeatNone": "No rows processed.",
        "ForceOptions": "Use --force only with --agent and --session.",
        "AgentPrerequisites": (
            "Cannot run {agent}: {Category} Id={Id} needs stored {columns}. "
            "No rows were processed."
        ),
        "AgentStart": (
            "Running {agent} only. Other agents' outputs will not be refreshed."
        ),
        "AgentLoopStart": "Running {agent} only, once per selected row.",
        "AgentFailures": "{agent} failed on {rows} row(s); see the Flag table.",
        "ConnectionStopped": (
            "{error} Run stopped without flagging the interrupted row. "
            "Previously saved results in {path} were kept."
        ),
    }

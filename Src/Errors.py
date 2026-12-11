"""Global error registry (Ruff-style codes, standardized project-wide)."""

from typing import ClassVar, NoReturn


class Errors:
    codes: ClassVar[dict[str, str]] = {
        "IN001": "No matching tables found in the input database.",
        "EX002": "Statement text cannot be empty.",
        "EX003": "Prediction must be Sarcasm or Not sarcasm.",
        "EX004": "Prediction probability must be between 0 and 1.",
        "EX005": "Explainer prompt message could not be rebuilt.",
        "GU001": "Statement text and analysis cannot be empty.",
        "GU002": "Prediction must be Sarcasm or Not sarcasm.",
        "GU003": "Prediction probability must be between 0 and 1.",
        "GU004": "Guidance prompt message could not be rebuilt.",
        "CO001": "Statement text, analysis and guidance cannot be empty.",
        "CO002": "Prediction must be Sarcasm or Not sarcasm.",
        "CO003": "Prediction probability must be between 0 and 1.",
        "CO004": "Correction prompt message could not be rebuilt.",
        "BO001": "No matching Questionary row found for the supplied sample.",
        "BO002": "XGBoost artifact for the requested fold could not be found.",
        "BO003": "XGBoost output was not a finite number between 0 and 1.",
        "BO004": (
            "Boost artifact metadata is invalid or uses an "
            "unsupported model class."
        ),
        "OP002": (
            "Opening must contain exactly three words, without "
            "the classification prefix."
        ),
        "OP003": "Opening agent name must contain only letters.",
        "SE001": "Session is not initialized before the agent was created.",
        "RA001": (
            "Rank every supplied format exactly once, using contiguous ranks "
            "from 1 and scores in non-increasing order."
        ),
        "RA002": "Return a priority probability for every review option.",
        "RA003": "Ranker inputs changed before its findings could be saved.",
        "DE001": "The session row changed before the verdict could be saved.",
        "AS001": (
            "The advisory decision model "
            "perplexity/pplx-decider-v1.3:free did not return a usable result "
            "from the configured service. Check model availability, "
            "authentication (OPENROUTER_API_KEY or REMOTE_API_KEY), and the "
            "Decisions endpoint. "
            "No replacement model was used. Continue using deterministic "
            "assistance and the existing writing instructions."
        ),
        "PR001": "Set OPENROUTER_API_KEY to consult the decision agents.",
        "PR002": (
            "Use an HTTP(S) URL with a host and no credentials, query, "
            "or fragment."
        ),
        "PR003": "Use an API key without whitespace for remote authentication.",
        "PR004": "Could not connect to the model service after 3 attempts.",
        "PT001": "Unknown regex rule or category.",
        "TO001": (
            "This tool has already been used for this input row. "
            "Reuse its previous result without calling it again."
        ),
    }

    def fail(self, code: str, error: type[Exception] = ValueError) -> NoReturn:
        message = f"{code}: {self.codes[code]}"
        raise error(message)

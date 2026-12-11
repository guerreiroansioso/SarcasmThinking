"""Deterministic procedural assistance and permitted answer layouts."""

from itertools import product
from typing import ClassVar, Literal

from pydantic import BaseModel

Task = Literal["Explainer", "Guidance"]
Classification = Literal["Sarcasm", "Not sarcasm"]
Pattern = Literal["Contrast", "Hyperbole", "Question", "Literal", "Mixed"]


class Layout(BaseModel):
    id: str
    description: str
    minWords: int
    maxWords: int
    sentences: int
    actions: int


class Advice(BaseModel):
    task: Task
    classification: Classification
    pattern: Pattern
    steps: list[str]
    cautions: list[str]
    formats: list[Layout]


class Coach:
    usage: ClassVar[str] = (
        "Required decision steps: rank consults a separate decision model "
        "about permitted formats - call it before drafting and follow its "
        "ranking. decide asks that model yes/no questions about a draft's "
        "response patterns - call it on the complete draft before the final "
        "answer, and revise the draft if the assessment indicates a pattern "
        "you can fix. These tools are advisory, not validators. They "
        "do not change the supplied classification or the output contract. "
        "Other assistance is optional: inspect reports exact surface "
        "elements, not intent. help offers procedural guidance. compose "
        "supplies examples made only from independent synthetic inputs, "
        "never the input database. The decision model consults OpenRouter "
        "and requires OPENROUTER_API_KEY. If a "
        "decision tool is unavailable, use the deterministic assistance "
        "and the existing instructions instead. "
        "Never copy synthetic example facts into an answer about the source. "
        "Use check as already instructed to reserve the final opening."
    )
    steps: ClassVar[dict[Pattern, list[str]]] = {
        "Contrast": [
            "Separate the literal evaluation from the described event.",
            "Check whether context supports a different intended evaluation.",
            "Describe a contrast only when the source supplies evidence.",
        ],
        "Hyperbole": [
            "Identify the scale or degree expression in its complete clause.",
            "Distinguish ordinary emphasis from an implausibly extreme claim.",
            "Relate exaggeration to the point without assuming it is mockery.",
        ],
        "Question": [
            "Identify the proposition questioned, not only the question mark.",
            "Consider genuine information seeking and an implied assertion.",
            "Keep uncertainty explicit when context does not distinguish them.",
        ],
        "Literal": [
            "Identify the direct claim, warning, request, or comparison.",
            "Explain its communicative purpose using the actual source.",
            "Do not invent irony merely because wording is strong.",
        ],
        "Mixed": [
            "Inspect surface elements without assigning semantic labels.",
            "Compare plausible readings of complete clauses and their context.",
            "Choose only the elements relevant to the requested response.",
        ],
    }
    openings: ClassVar[dict[Task, list[tuple[str, str]]]] = {
        "Explainer": [
            ("SubjectFirst", "Begin with the subject, then its purpose."),
            ("EvidenceFirst", "Begin with evidence, then its meaning."),
            ("MeaningFirst", "Begin with the point, then supporting wording."),
        ],
        "Guidance": [
            ("SubjectFirst", "Begin with the subject, then direction."),
            ("PurposeFirst", "Begin with the point, then the approach."),
            ("ActionFirst", "Begin with the change or preservation."),
        ],
    }

    def offer(self, task: Task, classification: Classification) -> list[Layout]:
        match task:
            case "Explainer":
                minWords, maxWords, actions = 20, 40, [0]
            case "Guidance":
                minWords, maxWords = 30, 55
                actions = [2, 3] if classification == "Sarcasm" else [2]

        formats: list[Layout] = []
        dimensions = product(self.openings[task], [1, 2], actions)

        for (name, description), sentences, count in dimensions:
            formats.append(
                Layout(
                    id=f"{name}{sentences}Sentence{count}Action",
                    description=description,
                    minWords=minWords,
                    maxWords=maxWords,
                    sentences=sentences,
                    actions=count,
                )
            )

        return formats

    def help(
        self, task: Task, classification: Classification, pattern: Pattern
    ) -> Advice:
        """Offer a reproducible procedure, not a judgment about the source."""
        steps = list(self.steps[pattern])

        match task, classification:
            case "Explainer", _:
                steps.append(
                    "Write compact prose explaining the given classification."
                )
            case "Guidance", "Sarcasm":
                steps.append(
                    "Describe a practical approach, followed by two or three "
                    "short numbered actions, without writing the correction."
                )
            case "Guidance", "Not sarcasm":
                steps.append(
                    "Explain why the wording can remain, followed by exactly "
                    "two short numbered preservation actions."
                )

        return Advice(
            task=task,
            classification=classification,
            pattern=pattern,
            steps=steps,
            cautions=[
                "This is procedural help, not additional source evidence.",
                "Retain the existing word limits and opening reservation.",
                "Surface cues alone cannot establish sarcasm or intent.",
            ],
            formats=self.offer(task, classification),
        )

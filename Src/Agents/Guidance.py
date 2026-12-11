"""Guidance agent for sarcasm correction guidance."""

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking

from Agents.Guard import Guard, StoredPrediction
from Errors import Errors
from Session import Session
from Tools.Coach import Classification
from Tools.Opening import Opening
from Tools.Response import Response
from Tools.Verifier import Verifier


class Deps(BaseModel):
    category: str
    rowId: int
    statement: str
    analysis: str
    classification: str | None = None
    probability: float | None = None
    feedback: str | None = None
    previous: str | None = None
    calls: dict[str, str] = Field(default_factory=dict)


class Guidance:
    examples: ClassVar[dict[str, str]] = {
        "Not sarcasm": (
            "Statement: If that's true, then Freedom of Speech is doomed. "
            "Harassment is subjective. Now I can claim that a book I don't "
            "like is harassing me, and it will be banned.\n"
            "Response:\n"
            "Clearly the point is made that free speech could be threatened "
            "if any personal dislike of a book is treated as harassment and "
            "leads to bans, and the language is literal and straightforward "
            "without any hint of irony, as expressed in the phrase "
            '"Freedom of Speech is doomed".\n\n'
            "1. Preserve literal warning\n"
            "2. Keep direct phrasing\n\n"
            "Statement: Just like the plastic gun fear, the armour piercing "
            "bullet fear was built upon misinformation and myth.\n"
            "Response:\n"
            "Sentence already conveys a direct claim that both the plastic "
            "gun panic and the armour piercing bullet panic rest on false "
            "information, presenting the idea plainly without any ironic "
            'tone, as shown by the phrase "built upon misinformation and '
            'myth".\n\n'
            "1. Keep literal framing\n"
            "2. Retain clear comparison"
        ),
        "Sarcasm": (
            "Statement: Neener neener - is it time to go in from the "
            "playground yet?\n"
            "Response:\n"
            "Consider removing the teasing chant and replacing it with a "
            "straightforward question about leaving the playground, so the "
            "tone becomes sincere rather than mocking, and the listener can "
            'respond without feeling ridiculed by the phrase "Neener '
            'neener".\n\n'
            "1. Drop teasing chant\n"
            "2. Ask directly about leaving\n"
            "3. Use neutral language\n\n"
            "Statement: so we would penalize financially those who want "
            "to have kids?\n"
            "Response:\n"
            "Replace the sarcastic question with a straightforward statement "
            "that simply notes that imposing a monetary charge on individuals "
            "who desire children would be unreasonable and inequitable, for "
            'example "penalize financially those who want to have kids".\n\n'
            "1. Remove sarcastic tone\n"
            "2. State fairness plainly\n"
            "3. Avoid rhetorical question"
        ),
    }
    role: ClassVar[str] = "You are a guidance writer for sarcasm correction."
    objective: ClassVar[str] = (
        "Provide natural, practical guidance for removing sarcasm, or "
        "explain why literal wording should remain unchanged. Match the "
        "flowing paragraph and short numbered actions in the examples."
    )
    rules: ClassVar[str] = (
        "- Start with a complete, natural sentence about the specific "
        "subject or a practical action. Do not prepend a three word label, "
        "a heading, or filler to an otherwise complete sentence.\n"
        "- For Sarcasm, explain which mocking wording or device to remove, "
        "how to state the point directly, and which substantive point to "
        "retain. Describe the change in prose, not a substitution template "
        "or a sequence of replacement commands. Do not write a corrected "
        "version of the statement.\n"
        "- For Not sarcasm, explain briefly why the literal wording already "
        "conveys its point. Do not suggest edits, soften criticism, or "
        "supply replacements. The actions must preserve existing features.\n"
        "- Use the statement as the source of truth. Background analysis "
        "is context only, not a source of quotations or additional facts.\n"
        "- Quotations are optional. Use at most one short excerpt in ASCII "
        "double quotes, copied character for character from the statement. "
        "Never put paraphrases or proposed wording in quotes. Preserve "
        "punctuation and apostrophes inside an excerpt.\n"
        "- Preserve the information, criticism, and argumentative stance. "
        "Remove only the sarcastic effect, never a legitimate criticism. "
        "Do not substitute agreement for disagreement or invent self "
        "criticism, motives, facts, or people.\n"
        "- Present accusations as claims, not established facts. Keep the "
        "prose plain and objective without detached labels such as speaker "
        "or opponent, or addressing the reader.\n"
        "- Never use semicolons or em-dashes anywhere in the response."
    )
    output: ClassVar[str] = (
        "- Write one flowing paragraph of 30 to 55 words, normally one or "
        "two sentences, then a blank line and the numbered list.\n"
        "- For Sarcasm, end with 2 to 3 numbered items. For Not sarcasm, "
        "end with exactly two numbered items.\n"
        "- Put each numbered action on its own line in the form "
        "'1. Action words', using an imperative of 2 to 6 words. "
        "The list supplements the paragraph rather than replacing it.\n"
        "- Begin directly with the specific subject or practical action, "
        "integrated into one complete grammatical sentence.\n"
        "- No classification prefix, headings, or notes."
    )
    instructions: ClassVar[str] = "\n\n".join(
        [
            role,
            objective,
            "Rules:\n" + rules,
            "Output:\n" + output,
        ]
    )

    def __init__(self, inputFile: str | Path | None = None) -> None:
        self.opening = Opening(Session().get(), "Guidance")
        self.opening.create()
        self.verifier = Verifier()
        self.response = Response()

        provider = Session().provider
        self.settings = provider.configure()
        self.guard: Guard[Deps] = Guard(
            lambda label, deps: self.build(
                label, deps.statement, deps.analysis
            ),
            inputFile,
            invalidLabel="GU002",
            invalidProbability="GU003",
            rewriteFailed="GU004",
            agent="Guidance",
        )
        self.agent = Agent(
            provider.build(),
            instructions=self.instructions,
            model_settings=self.settings,
            deps_type=Deps,
            retries=0,
            capabilities=[Thinking(effort="high"), self.guard],
        )

    def resolve(self, deps: Deps) -> Classification:
        match deps.classification:
            case "Sarcasm" | "Not sarcasm" as classification:
                return classification
            case _:
                Errors().fail("GU002")

    def build(self, classification: str, statement: str, analysis: str) -> str:
        if classification not in self.examples:
            Errors().fail("GU002")

        taskRule: str = (
            "Describe how to remove the mocking effect and express the "
            "same underlying point directly, in a flowing paragraph. "
            "Remove only the sarcastic effect, never the criticism itself. "
            "Follow it with short numbered actions, not replacement commands."
            if classification == "Sarcasm"
            else "This statement is not sarcastic. Do not propose any edits. "
            "Explain why the literal wording already conveys its point, "
            "keeping the stance and criticism intact. End with exactly "
            "two numbered actions identifying features to preserve."
        )

        return (
            f"Classification: {classification}\n"
            f"Statement: {statement}\n"
            f"Background analysis (context only): {analysis}\n"
            "Task:\n"
            f"{taskRule}\n"
            f"{self.output}\n"
            "Paired style examples:\n"
            f"{self.examples[classification]}"
        )

    def guide(
        self,
        category: str,
        rowId: int,
        statement: str,
        analysis: str,
        *,
        stored: StoredPrediction | None = None,
        previous: str | None = None,
    ) -> str:
        if not statement.strip() or not analysis.strip():
            Errors().fail("GU001")

        deps = Deps(
            category=category,
            rowId=rowId,
            statement=statement,
            analysis=analysis,
            previous=previous,
        )
        prompt = statement if stored is None else self.guard.fill(deps, stored)
        output = self.agent.run_sync(prompt, deps=deps).output

        return self.verifier.capitalizeFirst(output)

    def verify(
        self, output: str, statement: str, classification: str
    ) -> str | None:
        problem = self.verifier.verifyPunctuation(output)

        if problem is None:
            problem = self.verifier.verifyQuotes(output, statement)

        if problem is None:
            problem = self.verifier.verifySubstitutions(output, statement)

        if problem is None:
            problem = self.response.guide(output, classification)

        return problem

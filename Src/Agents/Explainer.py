"""Explainer agent for sarcasm explanations."""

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
    classification: str | None = None
    probability: float | None = None
    feedback: str | None = None
    previous: str | None = None
    calls: dict[str, str] = Field(default_factory=dict)


class Explainer:
    examples: ClassVar[dict[str, str]] = {
        "Not sarcasm": (
            "Statement: If that's true, then Freedom of Speech is doomed. "
            "Harassment is subjective. Now I can claim that a book I don't "
            "like is harassing me, and it will be banned.\n"
            "Response: Freedom of Speech is portrayed as literally endangered "
            "because subjective harassment definitions could let anyone label "
            "an unwanted book as harassing and have it banned, echoing the "
            'claim "Freedom of Speech is doomed".\n\n'
            "Statement: Just like the plastic gun fear, the armour piercing "
            "bullet fear was built upon misinformation and myth.\n"
            "Response: Plastic gun fear and armour piercing bullet fear are "
            "presented as literal panics that were constructed on "
            "misinformation and myth, as the claim says "
            '"built upon misinformation and myth".'
        ),
        "Sarcasm": (
            "Statement: Neener neener - is it time to go in from the "
            "playground yet?\n"
            "Response: Playground teasing chant pretends innocent curiosity "
            "while actually ridiculing the idea of leaving the playground "
            'by echoing childish taunt "Neener neener".\n\n'
            "Statement: so we would penalize financially those who want "
            "to have kids?\n"
            "Response: Questioning financial penalties for people who want "
            "children mocks the absurd suggestion by implying such punishment "
            "would be ridiculous and unfair."
        ),
    }
    role: ClassVar[str] = (
        "You are an explanation writer for sarcasm classification."
    )
    objective: ClassVar[str] = (
        "Explain why the statement fits the supplied classification in "
        "compact, flowing prose. Connect its specific meaning to literal "
        "intent or mockery rather than presenting an analytical checklist."
    )
    rules: ClassVar[str] = (
        "- Start with the specific subject or idea and continue it as a "
        "complete grammatical sentence. Do not copy an opening fragment "
        "and then restart the sentence, add filler, or use a heading.\n"
        "- Weave the evidence and its meaning into the explanation. Do not "
        'write stock labels such as "The expression is", "The mechanism is", '
        '"The speaker", or "the opponent", or list absent devices.\n'
        "- For Sarcasm, connect the apparent meaning to the mocking intent "
        "or contradiction. Name a device only when it genuinely applies. "
        "Do not call every criticism or question mock agreement.\n"
        "- For Not sarcasm, explain the sincere purpose, such as a literal "
        "warning, direct criticism, comparison, or genuine question. "
        "A rhetorical question or hyperbole alone does not imply sarcasm.\n"
        "- Quotations are optional. Use at most one short excerpt in ASCII "
        "double quotes, copied character for character from the statement. "
        "Never put a paraphrase in quotes. Preserve punctuation and "
        "apostrophes inside an excerpt. Otherwise paraphrase without quotes.\n"
        "- Keep the tone plain, objective, and grounded. Present disputed "
        "claims as claims, not established facts. Do not address the reader.\n"
        "- Never use semicolons or em-dashes anywhere in the response.\n"
        "- Do not add facts or change the position."
    )
    output: ClassVar[str] = (
        "- Return one compact paragraph, normally one sentence of 20 to 40 "
        "words. Use a second sentence only when needed for clarity.\n"
        "- Do not write the classification prefix: the final output "
        "prepends it automatically.\n"
        "- Begin with the specific subject or idea, integrated into "
        "one complete grammatical sentence."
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
        self.opening = Opening(Session().get(), "Explainer")
        self.opening.create()
        self.verifier = Verifier()
        self.response = Response()

        provider = Session().provider
        self.settings = provider.configure()
        self.guard: Guard[Deps] = Guard(
            lambda label, deps: self.build(label, deps.statement),
            inputFile,
            invalidLabel="EX003",
            invalidProbability="EX004",
            rewriteFailed="EX005",
            agent="Explainer",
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
                Errors().fail("EX003")

    def build(self, classification: str, statement: str) -> str:
        if classification not in self.examples:
            Errors().fail("EX003")

        return (
            "Explain the supplied classification in the same concise, "
            "natural style as the paired examples. Discuss the statement "
            "itself, not the steps of an analysis.\n"
            f"Classification: {classification}\n"
            f"Statement: {statement}\n"
            "Communication Rules:\n"
            "- Begin with the specific subject or idea, integrated into "
            "the complete sentence.\n"
            "- Do not write the classification prefix: the final output "
            "prepends it automatically.\n"
            f"{self.output}\n"
            "Paired style examples (Response is the body only, without "
            "a classification prefix):\n"
            f"{self.examples[classification]}"
        )

    def compose(self, output: str, classification: str) -> str:
        output = self.verifier.capitalizeFirst(output)

        if classification:
            return f"{classification}: {output}"

        return output

    def explain(
        self,
        category: str,
        rowId: int,
        statement: str,
        *,
        stored: StoredPrediction | None = None,
        previous: str | None = None,
    ) -> str:
        if not statement.strip():
            Errors().fail("EX002")

        deps = Deps(
            category=category,
            rowId=rowId,
            statement=statement,
            previous=previous,
        )
        prompt = statement if stored is None else self.guard.fill(deps, stored)
        output = self.agent.run_sync(prompt, deps=deps).output

        return self.compose(output, deps.classification or "")

    def verify(
        self, output: str, statement: str, classification: str
    ) -> str | None:
        output = output.removeprefix(f"{classification}: ")
        problem = self.verifier.verifyPunctuation(output)

        if problem is None:
            problem = self.verifier.verifyQuotes(output, statement)

        if problem is None:
            problem = self.response.explain(output)

        return problem

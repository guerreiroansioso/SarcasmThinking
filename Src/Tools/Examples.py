"""Coherent examples composed exclusively from authored synthetic inputs."""

from typing import Annotated, ClassVar

from pydantic import BaseModel, Field

from Tools.Coach import Classification, Pattern


class Scenario(BaseModel):
    id: str
    device: str
    problem: str
    issue: str
    goal: str


class Technique(BaseModel):
    id: Pattern
    template: str
    interpretation: str


class Source(BaseModel):
    id: str
    kind: str
    text: str


class Example(BaseModel):
    origin: str = "AuthoredSynthetic"
    pattern: Pattern
    classification: Classification
    statement: str
    explanation: str
    guidance: str
    sources: list[Source]


class Selection(BaseModel):
    pattern: Pattern
    variant: int = Field(ge=0)


class Examples:
    scenarios: ClassVar[list[Scenario]] = [
        Scenario(
            id="Locker",
            device="parcel locker",
            problem="sends access codes after collection closes",
            issue="sending access codes after collection closes",
            goal="access codes should arrive before collection closes",
        ),
        Scenario(
            id="Garden",
            device="garden timer",
            problem="waters the pavement instead of the seedlings",
            issue="watering the pavement instead of the seedlings",
            goal="the water should reach the seedlings",
        ),
        Scenario(
            id="Museum",
            device="museum audio guide",
            problem="describes a painting in an empty alcove",
            issue="describing a painting in an empty alcove",
            goal="the descriptions should match the displayed paintings",
        ),
        Scenario(
            id="Ferry",
            device="ferry display",
            problem="announces boarding after the ferry has departed",
            issue="announcing boarding after the ferry has departed",
            goal="boarding announcements should precede departure",
        ),
        Scenario(
            id="Bakery",
            device="bakery kiosk",
            problem="prints queue tickets after the counter closes",
            issue="printing queue tickets after the counter closes",
            goal="queue tickets should be issued while service is available",
        ),
        Scenario(
            id="Observatory",
            device="observatory roof",
            problem="opens after the viewing session ends",
            issue="opening after the viewing session ends",
            goal="the roof should open during the viewing session",
        ),
    ]
    techniques: ClassVar[list[Technique]] = [
        Technique(
            id="Contrast",
            template="What excellent service: the {device} {problem}.",
            interpretation="apparent approval conflicts with failure",
        ),
        Technique(
            id="Hyperbole",
            template="The {device} deserves a thousand trophies for {issue}.",
            interpretation="excessive praise magnifies criticism",
        ),
        Technique(
            id="Question",
            template=(
                "Could the {device} possibly be more helpful when it {problem}?"
            ),
            interpretation="a question expresses mock approval of the failure",
        ),
        Technique(
            id="Literal",
            template="The {device} {problem}, so {goal}.",
            interpretation="a direct complaint identifies a practical need",
        ),
    ]
    # fmt: off
    styles: ClassVar[list[str]] = [
        "SubjectFirst", "MeaningFirst", "EvidenceFirst",
    ]
    # fmt: on

    def write(
        self, scenario: Scenario, technique: Technique, style: str
    ) -> Example:
        values = scenario.model_dump()
        statement = technique.template.format_map(values)
        literal = technique.id == "Literal"
        explanation = (
            f"The {scenario.device} is criticized directly for "
            f"{scenario.issue}, with a practical requirement stated openly "
            "rather than through a reversal of the apparent meaning."
            if literal
            else f"The {scenario.device} receives apparent praise despite "
            f"{scenario.issue}, so the approving wording conveys criticism "
            "of the described failure rather than genuine satisfaction."
        )

        match literal, style:
            case True, "EvidenceFirst":
                explanation = (
                    f"The description of {scenario.issue} supports a direct "
                    f"complaint about the {scenario.device}, expressing a "
                    "practical requirement openly rather than through "
                    "ironic approval."
                )
                paragraph = (
                    f"Direct wording about {scenario.issue} states the "
                    "complaint plainly. Preserve that practical focus and "
                    f"the requirement that {scenario.goal}, because the "
                    "message already communicates its criticism without "
                    "relying on apparent praise or an implied reversal."
                )
            case True, "MeaningFirst":
                explanation = (
                    f"A practical requirement for the {scenario.device} "
                    f"accompanies a direct complaint about {scenario.issue}, "
                    "so the criticism is stated openly rather than implied "
                    "through an approving reversal."
                )
                paragraph = (
                    f"Preserving the direct complaint about the "
                    f"{scenario.device} keeps its practical purpose clear. "
                    f"The statement explicitly says that {scenario.goal}, "
                    "so its criticism can remain literal without introducing "
                    "a different tone or proposing a correction."
                )
            case True, _:
                paragraph = (
                    f"The {scenario.device} is described through a direct "
                    f"complaint about {scenario.issue}. Keep that literal "
                    f"framing and the stated requirement that {scenario.goal}, "
                    "because the point is already expressed without an "
                    "ironic reversal."
                )
            case False, "EvidenceFirst":
                explanation = (
                    f"Apparent approval of {scenario.issue} contrasts with "
                    f"the practical failure involving the {scenario.device}, "
                    "so the wording communicates criticism rather than "
                    "sincere satisfaction."
                )
                paragraph = (
                    f"The complaint about {scenario.issue} should remain "
                    f"explicit when discussing the {scenario.device}. "
                    "Describe an approach that replaces the approving "
                    "presentation with direct dissatisfaction while retaining "
                    "the practical point, without adding reasons or writing "
                    "a replacement statement."
                )
            case False, "MeaningFirst":
                explanation = (
                    f"Dissatisfaction with the {scenario.device} is conveyed "
                    f"through apparent approval of {scenario.issue}, reversing "
                    "the approving surface evaluation to criticize the "
                    "described failure instead."
                )
                paragraph = (
                    "Express the practical dissatisfaction directly instead "
                    f"of praising the {scenario.device}. Keep the complaint "
                    f"about {scenario.issue} and describe the desired "
                    "improvement without the approving framing, so the "
                    "original criticism remains clear without mockery."
                )
            case _:
                paragraph = (
                    f"The {scenario.device} can be discussed through its "
                    f"actual problem of {scenario.issue}, rather than apparent "
                    "approval of that failure. Describe a direct approach "
                    "that retains the practical complaint while removing "
                    "the mocking presentation."
                )

        actions = (
            ["Keep literal framing", "Retain the practical requirement"]
            if literal
            else ["Remove mocking approval", "Retain the practical complaint"]
        )
        lines: list[str] = []

        for index, action in enumerate(actions, start=1):
            lines.append(f"{index}. {action}")

        return Example(
            pattern=technique.id,
            classification="Not sarcasm" if literal else "Sarcasm",
            statement=statement,
            explanation=explanation,
            guidance=paragraph + "\n\n" + "\n".join(lines),
            sources=[
                Source(
                    id=scenario.id,
                    kind="SyntheticSituation",
                    text=scenario.model_dump_json(),
                ),
                Source(
                    id=technique.id,
                    kind="SyntheticTechnique",
                    text=technique.model_dump_json(),
                ),
                Source(
                    id=style,
                    kind="SyntheticResponseStyle",
                    text=style,
                ),
            ],
        )

    def compose(
        self,
        pattern: Pattern = "Mixed",
        variant: Annotated[int, Field(ge=0)] = 0,
    ) -> list[Example]:
        """Mix situation, technique, and response-style inputs into three cases.

        All source inputs were independently authored in this module. Similarity
        is structural only. This tool accepts no source text, file, or row ID,
        and never reads or derives content from the input database.
        """
        selection = Selection(pattern=pattern, variant=variant)
        techniques: list[Technique] = []

        for technique in self.techniques:
            if selection.pattern in ["Mixed", technique.id]:
                techniques.append(technique)

        examples: list[Example] = []

        for offset in range(3):
            index = selection.variant + offset
            scenario = self.scenarios[index % len(self.scenarios)]
            technique = techniques[index % len(techniques)]
            styleIndex = (
                selection.variant // len(self.scenarios) + offset
            ) % len(self.styles)
            style = self.styles[styleIndex]
            examples.append(self.write(scenario, technique, style))

        return examples

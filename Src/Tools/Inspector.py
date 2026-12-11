"""Observable text elements, without semantic or sarcasm classification."""

from typing import ClassVar

from pydantic import BaseModel, Field


class Span(BaseModel):
    kind: str
    text: str
    start: int
    end: int
    closed: bool = True


class Inspection(BaseModel):
    original: str
    characters: int
    words: int
    lines: int
    numberedItems: int
    elements: list[Span] = Field(default_factory=list)
    scope: str = "SurfaceOnly"
    limitations: list[str] = Field(default_factory=list)


class Inspector:
    marks: ClassVar[dict[str, str]] = {
        "?": "QuestionMark",
        "!": "ExclamationMark",
        ";": "Semicolon",
        "—": "EmDash",
        ".": "Period",
    }
    # fmt: off
    lexicon: ClassVar[dict[str, list[str]]] = {
        "Negation": [
            "not", "Not", "NOT", "never", "Never", "no", "No", "neither",
            "nor", "cannot", "can't", "don't", "NON", "isn't", "wasn't", "NO",
            "wouldn't", "doesn't", "NOR", "Nor", "None", "none", "Nope", "nope",
        ],
        "ContrastMarker": [
            "but", "But", "BUT", "yet", "Yet", "YET", "although", "Although",
            "however", "However",
        ],
        "DegreeMarker": [
            "always", "Always", "every", "Every", "ever", "Ever", "so", "So",
            "absolutely", "Absolutely",
        ],
    }
    # fmt: on
    quotes: ClassVar[dict[str, str]] = {'"': '"', "“": "”"}

    def scan(self, text: str) -> list[Span]:
        elements: list[Span] = []
        start: int | None = None

        for index, character in enumerate(text + " "):
            isWord = character.isalnum() or character in ["'", "’"]

            if isWord and start is None:
                start = index

            if not isWord and start is not None:
                token = text[start:index]

                for kind, entries in self.lexicon.items():
                    if token in entries:
                        elements.append(
                            Span(kind=kind, text=token, start=start, end=index)
                        )

                start = None

            if character in self.marks:
                elements.append(
                    Span(
                        kind=self.marks[character],
                        text=character,
                        start=index,
                        end=index + 1,
                    )
                )

        return elements

    def extract(self, text: str) -> list[Span]:
        elements: list[Span] = []
        index = 0

        while index < len(text):
            character = text[index]

            if character not in self.quotes:
                index += 1
                continue

            closing = text.find(self.quotes[character], index + 1)
            closed = closing != -1
            end = closing + 1 if closed else len(text)
            elements.append(
                Span(
                    kind="Quotation",
                    text=text[index:end],
                    start=index,
                    end=end,
                    closed=closed,
                )
            )
            index = end

        return elements

    def inspect(self, text: str) -> Inspection:
        """Count surface elements and return exact, case-sensitive offsets.

        Question marks do not prove rhetorical intent. Lexical matches do not
        prove negation scope, contradiction, exaggeration, or sarcasm. Offsets
        are zero-based Python character indexes, with an exclusive end.
        """
        elements = self.scan(text)
        quotations = self.extract(text)
        elements.extend(quotations)
        elements.sort(key=lambda element: (element.start, element.end))
        numberedItems = 0

        for line in text.splitlines():
            number, separator, action = line.partition(". ")

            if separator and number.isdecimal() and action:
                numberedItems += 1

        return Inspection(
            original=text,
            characters=len(text),
            words=len(text.split()),
            lines=len(text.splitlines()),
            numberedItems=numberedItems,
            elements=elements,
            limitations=[
                (
                    "Only exact entries in the case-sensitive lexicon are "
                    "reported. Unmatched wording is not evidence of absence."
                ),
                (
                    "Punctuation counts are not sentence or intent judgments. "
                    "Negation scope, intent, and stance need context."
                ),
                (
                    "Double quotations are scanned literally, without "
                    "interpreting escaping, nesting, or single quotes."
                ),
            ],
        )

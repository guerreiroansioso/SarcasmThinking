"""Contract checks for the agents' response bodies."""

from Tools.Patterns import Patterns


class Response:
    def __init__(self) -> None:
        self.patterns = Patterns()

    def explain(self, output: str) -> str | None:
        problem = self.checkPrefix(output)

        if problem is not None:
            return problem

        if not self.patterns.check("ExplainerParagraph", output.strip()):
            words = len(output.split())

            return (
                f"The response has {words} words. "
                "Write one compact paragraph of 20 to 40 words."
            )

        return None

    def guide(self, output: str, classification: str | None) -> str | None:
        problem = self.checkPrefix(output)

        if problem is not None:
            return problem

        lines = output.splitlines()
        split = self.findBlank(lines)

        if split is None:
            return (
                "The response has no blank line. "
                "Write one flowing paragraph, a blank line, "
                "then the numbered list."
            )

        paragraph = " ".join(lines[:split])

        if not self.patterns.check("GuidanceParagraph", paragraph):
            words = len(paragraph.split())

            return (
                f"The paragraph has {words} words. "
                "Write one flowing paragraph of 30 to 55 words."
            )

        items = [line for line in lines[split:] if line.strip()]

        if (classification or "") == "Not sarcasm" and len(items) != 2:
            return (
                f"The list has {len(items)} items. "
                "End with exactly two numbered actions."
            )

        if (classification or "") != "Not sarcasm" and not 2 <= len(items) <= 3:
            return (
                f"The list has {len(items)} items. "
                "End with 2 to 3 numbered actions."
            )

        number = 1

        for line in items:
            if not self.patterns.check("ActionLine", line):
                return (
                    f'The line "{line}" is not a numbered action. '
                    "Use lines like '1. Action words', "
                    "2 to 6 words each."
                )

            if not line.startswith(f"{number}."):
                return (
                    f'The numbering jumps to "{line}". '
                    "Number the actions in order from 1."
                )

            number += 1

        return None

    def checkPrefix(self, output: str) -> str | None:
        if self.patterns.search("ClassificationPrefix", output):
            return (
                "The response includes a classification prefix. "
                "Write the body only; the prefix is added automatically."
            )

        return None

    def findBlank(self, lines: list[str]) -> int | None:
        index = 0

        while index < len(lines):
            if not lines[index].strip():
                return index

            index += 1

        return None

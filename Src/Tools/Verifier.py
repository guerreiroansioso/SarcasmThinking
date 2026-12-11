"""Deterministic grounding checks and light fixes for agent output text."""

from typing import ClassVar


class Verifier:
    marker: ClassVar[str] = "Replace "
    join: ClassVar[str] = " with "
    forbidden: ClassVar[list[str]] = [";", "—"]

    def capitalizeFirst(self, output: str) -> str:
        index = next(
            (i for i, char in enumerate(output) if char.isalpha()), None
        )

        if index is None:
            return output

        first = output[index]

        if first.isupper():
            return output

        return output[:index] + first.upper() + output[index + 1 :]

    def verifyPunctuation(self, output: str) -> str | None:
        for mark in self.forbidden:
            if mark in output:
                name = "a semicolon" if mark == ";" else "an em-dash"

                return (
                    f"The response contains {name}. "
                    "Rewrite without semicolons or em-dashes."
                )

        return None

    def verifyQuotes(self, output: str, statement: str) -> str | None:
        parts = output.split('"')
        index = 1

        while index < len(parts):
            excerpt = parts[index]

            if excerpt and excerpt not in statement:
                return (
                    f'The quoted excerpt "{excerpt}" does not appear in the '
                    "statement. Quote the exact words from the statement."
                )

            index += 2

        return None

    def verifySubstitutions(self, output: str, statement: str) -> str | None:
        for raw in output.splitlines():
            index = 0

            while True:
                start = raw.find(self.marker, index)

                if start == -1:
                    break

                rest = raw[start + len(self.marker) :]
                middle = rest.find(self.join)

                if middle == -1 and (
                    rest.startswith('"') or rest.endswith(self.join.rstrip())
                ):
                    return (
                        "The literal substitution is incomplete. Supply "
                        "the source excerpt and replacement."
                    )

                if middle == -1:
                    break

                source = rest[:middle]
                excerpt = self.trim(source)
                replacement = self.trim(rest[middle + len(self.join) :])

                if (
                    excerpt
                    and excerpt not in statement
                    and source.startswith('"')
                ):
                    return (
                        f'The excerpt "{excerpt}" does not appear in the '
                        "statement. Quote it verbatim."
                    )

                if excerpt and excerpt not in statement:
                    # A descriptive target is prose, not a literal excerpt.
                    break

                if not replacement:
                    return (
                        "The substitution could not be parsed. Use the form "
                        "'Replace <excerpt> with <replacement>'."
                    )

                if excerpt == replacement:
                    return (
                        f'The substitution replaces "{excerpt}" with the '
                        "identical text. Make a real change or propose none."
                    )

                index = len(raw)

        return None

    def trim(self, text: str) -> str:
        value = text.strip()

        for mark in ['"', "'"]:
            if (
                len(value) >= 2
                and value.startswith(mark)
                and (value.endswith(mark))
            ):
                value = value[1:-1].strip()

        if value.endswith("."):
            value = value[:-1].strip()

        return value

"""Tests for the agent response contract verifier."""

import pytest

from Tools.Response import Response


class ResponseCases:
    def make(self) -> Response:
        return Response()

    def explainer(self) -> str:
        return (
            "green red blue plain explanation that keeps the focus on the "
            "literal effect of the statement while stating the real "
            "meaning plainly and directly for the reader"
        )

    def guidance(self, items: list[str]) -> str:
        return (
            "red blue green plain guidance text that describes how to "
            "remove the mocking tone and state the same criticism "
            "directly and plainly for the reader while keeping the "
            "substance of the point intact throughout\n\n" + "\n".join(items)
        )

    def testExplainAcceptsValidBody(self) -> None:
        assert self.make().explain(self.explainer()) is None

    @pytest.mark.parametrize(
        "prefix", ["Classification: Sarcasm", "Sarcasm: green red"]
    )
    def testExplainRejectsClassificationPrefix(self, prefix: str) -> None:
        problem = self.make().explain(f"{prefix} {self.explainer()}")

        assert problem is not None
        assert "prefix" in problem

    def testExplainRejectsShortBody(self) -> None:
        problem = self.make().explain("red blue green plain")

        assert problem is not None
        assert "words" in problem

    def testExplainRejectsLongBody(self) -> None:
        body = " ".join(["green"] * 41)
        problem = self.make().explain(body)

        assert problem is not None
        assert "words" in problem

    def testGuideAcceptsValidSarcasmResponse(self) -> None:
        body = self.guidance(
            [
                "1. Drop teasing chant",
                "2. Ask about leaving",
                "3. Use neutral words",
            ]
        )

        assert self.make().guide(body, "Sarcasm") is None

    def testGuideAcceptsValidNotSarcasmResponse(self) -> None:
        body = self.guidance(
            [
                "1. Keep literal wording",
                "2. Keep direct phrasing",
            ]
        )

        assert self.make().guide(body, "Not sarcasm") is None

    def testGuideAcceptsLenientCountWithoutClassification(self) -> None:
        body = self.guidance(
            [
                "1. Drop teasing chant",
                "2. Ask about leaving",
                "3. Use neutral words",
            ]
        )

        assert self.make().guide(body, None) is None

    def testGuideRejectsClassificationPrefix(self) -> None:
        body = self.guidance(
            [
                "1. Keep literal wording",
                "2. Keep direct phrasing",
            ]
        )
        problem = self.make().guide(f"Sarcasm: {body}", "Sarcasm")

        assert problem is not None
        assert "prefix" in problem

    def testGuideRejectsShortParagraph(self) -> None:
        body = "too short\n\n1. Keep literal wording\n2. Keep direct phrasing"

        problem = self.make().guide(body, "Sarcasm")

        assert problem is not None
        assert "30 to 55" in problem

    def testGuideRejectsMissingBlankLine(self) -> None:
        paragraph = (
            "red blue green plain guidance text that describes how to "
            "remove the mocking tone and state the same criticism "
            "directly and plainly for the reader while keeping the "
            "substance of the point intact throughout"
        )

        problem = self.make().guide(
            f"{paragraph}\n1. Keep literal wording\n2. Keep direct phrasing",
            "Sarcasm",
        )

        assert problem is not None
        assert "blank line" in problem

    def testGuideRejectsThreeItemsWhenNotSarcasm(self) -> None:
        body = self.guidance(
            [
                "1. Drop teasing chant",
                "2. Ask about leaving",
                "3. Use neutral words",
            ]
        )

        problem = self.make().guide(body, "Not sarcasm")

        assert problem is not None
        assert "exactly two" in problem

    def testGuideRejectsFourItems(self) -> None:
        body = self.guidance(
            [
                "1. Drop teasing chant",
                "2. Ask about leaving",
                "3. Use neutral words",
                "4. Stay on topic here",
            ]
        )

        problem = self.make().guide(body, "Sarcasm")

        assert problem is not None
        assert "2 to 3" in problem

    def testGuideRejectsLongActionLine(self) -> None:
        body = self.guidance(
            [
                "1. Drop every single teasing chant word in the sentence",
                "2. Keep direct phrasing",
            ]
        )

        problem = self.make().guide(body, "Sarcasm")

        assert problem is not None
        assert "numbered action" in problem

    def testGuideRejectsSkippedNumbering(self) -> None:
        body = self.guidance(
            [
                "1. Keep literal wording",
                "3. Keep direct phrasing",
            ]
        )

        problem = self.make().guide(body, "Sarcasm")

        assert problem is not None
        assert "order" in problem

    def testGuideRejectsNonNumberedLineInList(self) -> None:
        body = self.guidance(
            [
                "1. Keep literal wording",
                "drop the sarcasm here",
            ]
        )

        problem = self.make().guide(body, "Sarcasm")

        assert problem is not None
        assert "numbered action" in problem

"""Deterministic surface observations preserve the exact input."""

import pytest

from Tools.Inspector import Inspector


class InspectorCases:
    def testPreservesOriginalAndOffsets(self) -> None:
        text = '  Not great, but "fine"?\n“Really!” — no;  '
        result = Inspector().inspect(text)

        assert result.original == text
        assert result.characters == len(text)
        assert result.words == len(text.split())
        assert result.lines == 2
        assert result.scope == "SurfaceOnly"
        assert len(result.limitations) == 3

        for element in result.elements:
            assert text[element.start : element.end] == element.text

    def testReportsQuotesWithoutChangingTypography(self) -> None:
        result = Inspector().inspect('"plain" and “curly”')
        quotes = []

        for element in result.elements:
            if element.kind == "Quotation":
                quotes.append(element.text)

        assert quotes == ['"plain"', "“curly”"]

    def testUnclosedQuoteIsNotFabricated(self) -> None:
        result = Inspector().inspect('An "unfinished excerpt')
        quote = result.elements[-1]

        assert quote.kind == "Quotation"
        assert quote.text == '"unfinished excerpt'
        assert quote.closed is False

    def testMatchesWholeTokensCaseSensitively(self) -> None:
        result = Inspector().inspect("nothing not Not nOt butterfly but But")
        words = []

        for element in result.elements:
            words.append(element.text)

        assert words == ["not", "Not", "but", "But"]

    def testCountsActionsNotDecimalProse(self) -> None:
        result = Inspector().inspect(
            "Version 1.2 is available.\n1. Keep the point\n2. Stay direct"
        )

        assert result.numberedItems == 2

    @pytest.mark.parametrize("text", ["", " \t", "\n"])
    def testEmptyAndWhitespaceInputs(self, text: str) -> None:
        result = Inspector().inspect(text)

        assert result.original == text
        assert result.words == 0
        assert result.elements == []

    def testDoesNotClassifyMeaning(self) -> None:
        result = Inspector().inspect("Really? Always helpful!")
        fields = result.model_dump()

        assert "classification" not in fields
        assert "rhetorical" not in fields
        assert "sarcasm" not in fields
        assert result == Inspector().inspect(result.original)

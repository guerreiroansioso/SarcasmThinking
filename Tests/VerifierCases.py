"""Tests for the deterministic grounding verifier."""

from Tools.Verifier import Verifier


class VerifierCases:
    def make(self) -> Verifier:
        return Verifier()

    def testQuotesPassWhenExcerptIsVerbatim(self) -> None:
        tool = self.make()
        statement = "oh hun i am sorry, i'll get right on that :)"
        output = 'Sarcasm: "oh hun i am sorry" is faux politeness.'

        assert tool.verifyQuotes(output, statement) is None

    def testQuotesRejectParaphrasedExcerpt(self) -> None:
        tool = self.make()
        statement = "oh hun i am sorry, i'll get right on that :)"
        output = 'Sarcasm: "o hun i am sorry" is faux politeness.'

        problem = tool.verifyQuotes(output, statement)

        assert problem is not None
        assert "o hun i am sorry" in problem

    def testQuotesRejectFabricatedExcerpt(self) -> None:
        tool = self.make()
        statement = "oh hun i am sorry, i'll get right on that :)"
        output = 'Sarcasm: "she is a cutter for sure" is quoted.'

        problem = tool.verifyQuotes(output, statement)

        assert problem is not None
        assert "she is a cutter for sure" in problem

    def testQuotesRejectExcerptWithDifferentCase(self) -> None:
        tool = self.make()
        statement = "Stop dishing out if you cant take it"
        output = 'Sarcasm: "stop dishing out if you cant take it" mocks.'

        problem = tool.verifyQuotes(output, statement)

        assert problem is not None

    def testQuotesPassWithoutQuotes(self) -> None:
        tool = self.make()

        assert (
            tool.verifyQuotes("Sarcasm: plain text here", "statement") is None
        )

    def testSubstitutionsPassWithVerbatimExcerpt(self) -> None:
        tool = self.make()
        statement = "stop dishing out if you cant take it"
        output = (
            "Replace stop dishing out if you cant take it "
            "with please refrain from further remarks"
        )

        assert tool.verifySubstitutions(output, statement) is None

    def testSubstitutionsRejectMissingExcerpt(self) -> None:
        tool = self.make()
        statement = "stop dishing out if you cant take it"
        output = 'Replace "zqx vvv" with clean wording here'

        problem = tool.verifySubstitutions(output, statement)

        assert problem is not None
        assert "zqx vvv" in problem

    def testSubstitutionsAllowDescriptiveGuidance(self) -> None:
        tool = self.make()
        statement = (
            "so we would penalize financially those who want to have kids?"
        )
        output = (
            "Replace the sarcastic question with a straightforward statement "
            "that imposing a monetary charge would be unfair."
        )

        assert tool.verifySubstitutions(output, statement) is None

    def testSubstitutionsAllowShortActionItem(self) -> None:
        tool = self.make()

        assert (
            tool.verifySubstitutions(
                "1. Replace sarcastic praise", "Well done Monty."
            )
            is None
        )

    def testSubstitutionsRejectIncompleteQuotedInstruction(self) -> None:
        tool = self.make()

        problem = tool.verifySubstitutions(
            'Replace "Well done Monty."', "Well done Monty."
        )

        assert problem is not None

    def testSubstitutionsRejectIdentityReplacement(self) -> None:
        tool = self.make()
        statement = "it is logically impossible to have no beliefs."
        output = (
            "Replace it is logically impossible to have no beliefs "
            "with it is logically impossible to have no beliefs."
        )

        problem = tool.verifySubstitutions(output, statement)

        assert problem is not None
        assert "identical" in problem

    def testSubstitutionsRejectEmptyReplacement(self) -> None:
        tool = self.make()
        statement = "stop dishing out if you cant take it"
        output = "Replace stop dishing out if you cant take it with"

        problem = tool.verifySubstitutions(output, statement)

        assert problem is not None

    def testSubstitutionsPassWithoutReplace(self) -> None:
        tool = self.make()

        assert (
            tool.verifySubstitutions(
                "No changes are necessary, everything is fine",
                "any statement",
            )
            is None
        )

    def testSubstitutionsStripsWrappingQuotes(self) -> None:
        tool = self.make()
        statement = "stop dishing out if you cant take it"
        output = (
            'Replace "stop dishing out if you cant take it" '
            'with "please refrain from further remarks"'
        )

        assert tool.verifySubstitutions(output, statement) is None

    def testSubstitutionsSkipInnerReplaceOccurrence(self) -> None:
        tool = self.make()
        statement = "Replace the oil filter often if it leaks"
        output = 'Replace "Replace the oil filter often" with keep it clean'

        assert tool.verifySubstitutions(output, statement) is None

    def testCapitalizeFirstUppercasesLeadingLowercase(self) -> None:
        output = self.make().capitalizeFirst("red blue green plain text")

        assert output == "Red blue green plain text"

    def testCapitalizeFirstKeepsLeadingUppercase(self) -> None:
        assert self.make().capitalizeFirst("Red blue green") == "Red blue green"

    def testCapitalizeFirstHandlesLeadingWhitespace(self) -> None:
        assert self.make().capitalizeFirst("  red blue") == "  Red blue"

    def testCapitalizeFirstSkipsNonLetters(self) -> None:
        assert self.make().capitalizeFirst('"quoted text"') == '"Quoted text"'

    def testCapitalizeFirstLeavesTextWithoutLetters(self) -> None:
        assert self.make().capitalizeFirst("123") == "123"
        assert self.make().capitalizeFirst("") == ""

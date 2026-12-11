"""Tests for the global CLI message registry."""

from typing import ClassVar

from Messages import Messages


class MessagesCases:
    helpKeys: ClassVar[list[str]] = [
        "App",
        "Input",
        "Max",
        "Out",
        "DryRun",
        "Debug",
        "Agent",
        "AgentSession",
        "Restart",
        "Force",
        "Loop",
        "Remote",
        "RemoteKey",
    ]
    outputKeys: ClassVar[list[str]] = [
        "RemoteKeyOptions",
        "InputNotFound",
        "SpecifyInput",
        "Wrote",
        "Session",
        "Loaded",
        "RowStart",
        "BoostDone",
        "ExplainDone",
        "GuideDone",
        "CorrectDone",
        "ReviewDone",
        "Progress",
        "Finished",
        "Failed",
        "AgentOptions",
        "AgentOutputExists",
        "AgentInputEmpty",
        "AgentPredictionFailed",
        "AgentSessionInvalid",
        "AgentSessionEmpty",
        "RestartOptions",
        "RestartOutput",
        "RestartInput",
        "RestartReport",
        "AgentProgress",
        "AgentComplete",
        "AgentRepeatProgress",
        "AgentDecisionProgress",
        "AgentRepeatNone",
        "ForceOptions",
        "AgentPrerequisites",
        "AgentStart",
        "AgentLoopStart",
        "AgentFailures",
        "ConnectionStopped",
    ]

    def testHelpCoversEveryKey(self) -> None:
        assert sorted(Messages.help) == sorted(self.helpKeys)

    def testOutputCoversEveryKey(self) -> None:
        assert sorted(Messages.output) == sorted(self.outputKeys)

    def testEveryMessageIsNonEmpty(self) -> None:
        for message in [*Messages.help.values(), *Messages.output.values()]:
            assert message.strip()

    def testWroteFormatsRowsAndPath(self) -> None:
        text = Messages.output["Wrote"].format(rows=5, path="Out/x.db")

        assert "5" in text
        assert "Out/x.db" in text

    def testInputNotFoundFormatsPath(self) -> None:
        assert "nope.db" in Messages.output["InputNotFound"].format(
            path="nope.db"
        )

    def testSessionFormatsSessionId(self) -> None:
        assert "abc123" in Messages.output["Session"].format(sessionId="abc123")

    def testLoadedFormatsRowsAndPath(self) -> None:
        text = Messages.output["Loaded"].format(rows=7, path="Input/x.db")

        assert "7" in text
        assert "Input/x.db" in text

    def testRowStartFormatsEveryField(self) -> None:
        text = Messages.output["RowStart"].format(
            index=2,
            total=24,
            Category="Generic",
            Id=7,
            Class="Notsarc",
        )

        assert "2/24" in text
        assert "Generic" in text
        assert "Id=7" in text
        assert "Notsarc" in text

    def testBoostDoneFormatsAllFields(self) -> None:
        text = Messages.output["BoostDone"].format(
            Prediction="Sarcasm",
            Probability=0.942858,
            Fold=1,
        )

        assert "Sarcasm" in text
        assert "0.943" in text
        assert "Fold=1" in text

    def testFinishedFormatsCategoryIdAndElapsed(self) -> None:
        text = Messages.output["Finished"].format(
            Category="Generic",
            Id=7,
            Elapsed=1.234,
        )

        assert "Generic" in text
        assert "Id=7" in text
        assert "1.23s" in text

    def testProgressIsRawLabel(self) -> None:
        progress = Messages.output["Progress"]

        assert progress == "Processing rows"
        assert progress.format() == progress

    def testFailedFormatsLocationAndReason(self) -> None:
        text = Messages.output["Failed"].format(
            Location="Guidance",
            Reason="guidance exploded",
        )

        assert "Guidance" in text
        assert "guidance exploded" in text

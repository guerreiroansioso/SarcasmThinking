"""Tests for the Harness pipeline (agents and booster mocked)."""

import json
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock, Mock

import pytest

from Agents.Boost import Boost, Prediction
from Agents.Correction import Correction
from Agents.Decider import Comparison, Decider, Drafts
from Agents.Explainer import Explainer
from Agents.Guard import StoredPrediction
from Agents.Guidance import Guidance
from Agents.Ranker import Finding, Ranker
from Harness import Harness
from Messages import Messages
from Report import Report
from Session import Session


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    Session().set(tmp_path / "session.db")

    def fakePredict(category: str, rowId: int) -> Prediction:
        return Prediction(label="Sarcasm", probability=0.9, fold=2)

    def fakeExplain(
        category: str,
        rowId: int,
        statement: str,
        *,
        previous: str | None,
        stored: StoredPrediction | None = None,
    ) -> str:
        return "the explanation"

    def fakeGuide(
        category: str,
        rowId: int,
        statement: str,
        analysis: str,
        *,
        previous: str | None,
        stored: StoredPrediction | None = None,
    ) -> str:
        return "the guidance"

    def fakeCorrect(
        category: str,
        rowId: int,
        statement: str,
        analysis: str,
        guidance: str,
        *,
        previous: str | None,
        stored: StoredPrediction | None = None,
    ) -> str:
        return "the correction"

    instance = Harness(Path("Input/Sarcasm.db"))
    monkeypatch.setattr(instance.boost, "predict", fakePredict)
    monkeypatch.setattr(instance.explainer, "explain", fakeExplain)
    monkeypatch.setattr(instance.guidance, "guide", fakeGuide)
    monkeypatch.setattr(instance.correction, "correct", fakeCorrect)
    monkeypatch.setattr(instance.ranker, "review", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        instance.decider, "decide", AsyncMock(return_value=True)
    )

    return instance


class HarnessCases:
    row: ClassVar[dict[str, Any]] = {
        "Category": "Generic",
        "Id": 7,
        "Class": "Sarcasm",
        "Original": "great job",
    }

    def testCorrectMapsPrediction(self, harness: Harness) -> None:
        result = harness.correct(dict(self.row))

        assert result["Prediction"] == "Sarcasm"
        assert result["Probability"] == 0.9
        assert result["Fold"] == 2

    def testCorrectFillsExplanationAndGuidance(self, harness: Harness) -> None:
        result = harness.correct(dict(self.row))

        assert result["Explanation"] == "the explanation"
        assert result["Guidance"] == "the guidance"

    @pytest.mark.parametrize("revise", [False, True])
    def testLoopReusesAcceptanceUntilCorrectionChanges(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch, revise: bool
    ) -> None:
        finding = "Ranker: Explainer 1. [priority 80.0%] (Q001) Focus issue?"
        explain = Mock(side_effect=["Draft", "Draft", "Revised"])
        guide = Mock(return_value="Same guidance")
        correction = "Same correction."
        final = "Revised correction." if revise else correction
        correct = Mock(side_effect=[correction, correction, final])
        clean = [
            "Ranker: Explainer selected 0.",
            "Ranker: Guidance selected 0.",
            "Ranker: Correction selected 0.",
        ]
        flagged = ["Ranker: Explainer selected 1.", finding, *clean[1:]]
        rank = AsyncMock(side_effect=[flagged, flagged, clean])
        judge = AsyncMock(return_value=True)
        boost = Mock(
            return_value=Prediction(label="Sarcasm", probability=0.9, fold=2)
        )
        assert harness.boost is not None
        monkeypatch.setattr(harness.boost, "predict", boost)
        monkeypatch.setattr(harness.explainer, "explain", explain)
        monkeypatch.setattr(harness.guidance, "guide", guide)
        monkeypatch.setattr(harness.correction, "correct", correct)
        monkeypatch.setattr(harness.ranker, "evaluate", rank)
        monkeypatch.setattr(harness.decider, "decide", judge)

        checkpoint = Mock()
        result = harness.correct(
            dict(self.row), loop=True, checkpoint=checkpoint
        )

        assert result["Explanation"] == "Revised"
        assert result["Corrected"] == final
        assert result["Judge"] == "Yes"
        assert Report.separator not in result["Report"]
        assert "Focus issue?" not in result["Report"]
        reference = checkpoint.call_args_list[1].args[0]["Report"]
        assert "Focus issue?" in reference
        assert explain.call_args.kwargs["previous"] == reference
        assert guide.call_args.kwargs["previous"] == reference
        assert correct.call_args.kwargs["previous"] == reference
        assert [call.args[-1] for call in guide.call_args_list] == [
            "Draft",
            "Draft",
            "Revised",
        ]
        assert [call.args[-2] for call in correct.call_args_list] == [
            "Draft",
            "Draft",
            "Revised",
        ]
        assert boost.call_count == 3
        assert rank.await_count == 3
        expected = [correction]

        if revise:
            expected.append(final)

        assert [call.args[0].correction for call in judge.await_args_list] == (
            expected
        )

    def testLoopStopsAfterThreeRetriesWhenRejectionPersists(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        correct = Mock(return_value="Same correction.")
        monkeypatch.setattr(harness.correction, "correct", correct)
        monkeypatch.setattr(
            harness.decider, "decide", AsyncMock(return_value=False)
        )

        result = harness.correct(dict(self.row), loop=True)

        assert correct.call_count == 4
        assert Report.separator not in result["Report"]
        assert result["Report"].count("Judge: No") == 1
        assert correct.call_args.kwargs["previous"] == result["Report"]

    def testFailedDeciderOnRetryKeepsPublishedProgress(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        correct = Mock(side_effect=["First correction.", "Second correction."])
        decide = AsyncMock(side_effect=[False, ValueError("Failed to decide")])
        monkeypatch.setattr(harness.correction, "correct", correct)
        monkeypatch.setattr(harness.decider, "decide", decide)
        checkpoint = Mock()

        result = harness.correct(
            dict(self.row), loop=True, checkpoint=checkpoint
        )

        assert checkpoint.call_count == 4
        first = checkpoint.call_args_list[1].args[0]
        retry = checkpoint.call_args_list[2].args[0]
        assert 'Correction: "First correction."' in first["Report"]
        assert "Judge: No" in first["Report"]
        assert result["Corrected"] == "Second correction."
        assert result["Report"] == retry["Report"]
        assert 'Correction: "Second correction."' in result["Report"]
        assert "Judge: Pending" in result["Report"]
        assert [flag["Location"] for flag in result["Flag"]] == ["Decider"]

    @pytest.mark.parametrize("failedReview", ["Ranker", "Decider"])
    def testLoopNeedsBothReviewsBeforeRetrying(
        self,
        harness: Harness,
        monkeypatch: pytest.MonkeyPatch,
        failedReview: str,
    ) -> None:
        correct = Mock(return_value="lowercase correction")
        monkeypatch.setattr(harness.correction, "correct", correct)
        finding = "Ranker: Explainer 1. [priority 80.0%] (Q001) Focus issue?"

        match failedReview:
            case "Ranker":
                rank = AsyncMock(side_effect=ValueError("Failed"))
                judge = AsyncMock(return_value=False)
            case _:
                rank = AsyncMock(
                    return_value=[
                        "Ranker: Explainer selected 1.",
                        finding,
                        "Ranker: Guidance selected 0.",
                        "Ranker: Correction selected 0.",
                    ]
                )
                judge = AsyncMock(side_effect=ValueError("Failed"))

        monkeypatch.setattr(harness.ranker, "evaluate", rank)
        monkeypatch.setattr(harness.decider, "decide", judge)

        result = harness.correct(dict(self.row), loop=True)

        correct.assert_called_once()
        rank.assert_awaited_once()
        judge.assert_awaited_once()
        if failedReview == "Decider":
            assert "Judge: Pending" in result["Report"]
            assert finding in harness.formatter.expandRanking(result["Ranker"])
            assert "Focus issue?" in result["Report"]
            assert [flag["Location"] for flag in result["Flag"]] == ["Decider"]
        else:
            assert "Ranker: Unavailable" in result["Report"]
            assert "Judge: No" in result["Report"]
            assert [flag["Location"] for flag in result["Flag"]] == ["Ranker"]
            assert Report.separator not in result["Report"]

    def testCorrectKeepsFirstDraftsAndRecordsAdvice(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rank = AsyncMock(
            return_value=[
                Finding(
                    stage="Guidance",
                    code="Q057",
                    probability=0.24,
                    question=harness.ranker.options["Q057"],
                ),
                Finding(
                    stage="Correction",
                    code="Q001",
                    probability=0.68,
                    question=harness.ranker.options["Q001"],
                ),
            ]
        )
        decide = AsyncMock(return_value=False)
        select = AsyncMock(
            return_value={"Explainer": 0, "Guidance": 0, "Correction": 1}
        )
        monkeypatch.setattr(harness.ranker, "review", rank)
        monkeypatch.setattr(harness.ranker, "select", select)
        monkeypatch.setattr(harness.decider, "decide", decide)

        result = harness.correct(dict(self.row))

        assert result["Corrected"] == "the correction"
        assert result["Judge"] == "No"
        drafts = Drafts(
            classification="Sarcasm",
            statement="great job",
            drafts={
                "Explainer": "the explanation",
                "Guidance": "the guidance",
                "Correction": "the correction",
            },
        )
        rank.assert_awaited_once_with(drafts)
        select.assert_awaited_once_with(
            harness.ranker.shortlist(drafts, rank.return_value)
        )
        decide.assert_awaited_once_with(
            Comparison(original="great job", correction="the correction")
        )
        sections = result["Report"].split("\n\n")
        assert sections == [
            'Original: "great job"',
            'Predict: "Sarcasm"',
            'Explainer: "the explanation"',
            'Guidance: "the guidance"',
            'Correction: "the correction"',
            (
                "Ranker: Explainer selected 0.\n"
                "        Guidance selected 0.\n"
                "        Correction selected 1.\n"
                "        Correction 1. [priority 68.0%] (Q001) "
                + harness.ranker.options["Q001"]
            ),
            "Judge: No",
        ]
        assert result["Ranker"] == sections[5]
        assert result["Flag"] is None

    def testReportKeepsMultilineResponsesInTheirFields(
        self, harness: Harness
    ) -> None:
        source = (
            'Bom trabalho.\nRanker: "texto original"\n'
            "Class: Also original text." + Report.separator + r"Literal \n."
        )
        result = harness.correct(dict(self.row, Original=source))
        formatter = Report()
        report = result["Report"]
        quoted = json.dumps(source, ensure_ascii=False)
        original = formatter.render(source, "Original", multiline=True)
        legacy = report.replace(f"Original: {original}", f"Original: {quoted}")

        assert result["Original"] == source
        assert report.startswith('Original: "Bom trabalho.\nRanker: ')
        assert formatter.latest(report) == report
        assert formatter.latest(legacy + Report.separator + report) == report
        assert formatter.redact(report) == report
        assert formatter.read(report)["Original"] == quoted
        assert harness.confirmDecision(result)
        assert harness.confirmAcceptance(result)
        assert harness.confirmDecision(dict(result, Report=legacy))

    def testReportIdentifiesVerdictForAnEarlierCorrection(
        self, harness: Harness
    ) -> None:
        result = harness.correct(dict(self.row))
        revised = dict(result, Corrected="Revised correction.", Judge="No")
        revised["Report"] = (
            Report().create(revised, []) + '\nJudge draft: "the correction"'
        )

        lines = revised["Report"].splitlines()
        assert 'Correction: "Revised correction."' in lines
        assert "Judge: No" in lines
        assert 'Judge draft: "the correction"' in lines
        assert not harness.confirmDecision(revised)
        assert harness.find(revised) == {}

    @pytest.mark.parametrize("phase", ["review", "select"])
    def testFailedReviewerDoesNotDiscardTheOtherReview(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch, phase: str
    ) -> None:
        rank = AsyncMock(side_effect=ValueError("ranker unavailable"))
        decide = AsyncMock(return_value=True)
        monkeypatch.setattr(harness.ranker, phase, rank)
        monkeypatch.setattr(harness.decider, "decide", decide)

        result = harness.correct(dict(self.row))

        rank.assert_awaited_once()
        decide.assert_awaited_once()
        assert result["Corrected"] == "the correction"
        assert result["Judge"] == "Yes"
        assert result["Ranker"] is None
        assert "Ranker: Unavailable" in result["Report"].splitlines()
        assert "Judge: Yes" in result["Report"].splitlines()
        assert result["Flag"] == [
            {
                "Category": "Generic",
                "Id": 7,
                "Location": "Ranker",
                "Reason": "ranker unavailable",
            }
        ]

    def testFailedDeciderLeavesJudgeBlank(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decide = AsyncMock(side_effect=ValueError("decider unavailable"))
        monkeypatch.setattr(harness.decider, "decide", decide)

        result = harness.correct(dict(self.row))

        decide.assert_awaited_once()
        assert result["Corrected"] == "the correction"
        assert result["Judge"] is None
        assert "        Correction selected 0." in result["Ranker"].splitlines()
        assert "Judge: Pending" in result["Report"]
        assert 'Correction: "the correction"' in result["Report"]
        assert [flag["Location"] for flag in result["Flag"]] == ["Decider"]

    def testCorrectPreservesOriginalFields(self, harness: Harness) -> None:
        result = harness.correct(dict(self.row))

        assert result["Category"] == "Generic"
        assert result["Id"] == 7
        assert result["Class"] == "Sarcasm"
        assert result["Original"] == "great job"

    def testCorrectDoesNotMutateInputRow(self, harness: Harness) -> None:
        row = dict(self.row)

        harness.correct(row)

        assert "Prediction" not in row

    def testStatusReportsEachStage(self, harness: Harness) -> None:
        messages: list[str] = []
        harness.report = messages.append

        harness.correct(dict(self.row))

        assert any(
            message.startswith("  Boost: Sarcasm") for message in messages
        )
        assert Messages.output["ExplainDone"] in messages
        assert Messages.output["GuideDone"] in messages
        assert Messages.output["CorrectDone"] in messages
        assert Messages.output["ReviewDone"] in messages

    def testCorrectDoesNotRaiseWhenBoostFails(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(category: str, rowId: int):
            raise ValueError("boost exploded")

        monkeypatch.setattr(harness.boost, "predict", boom)
        decide = AsyncMock(return_value=True)
        monkeypatch.setattr(harness.decider, "decide", decide)

        result = harness.correct(dict(self.row))

        assert result["Prediction"] is None
        assert result["Probability"] is None
        assert result["Fold"] is None
        assert result["Explanation"] == "the explanation"
        assert result["Guidance"] == "the guidance"
        assert result["Corrected"] == "the correction"
        assert result["Judge"] == "Yes"
        assert "Predict: Pending" in result["Report"]
        assert "Ranker: Pending" in result["Report"]
        assert "Judge: Yes" in result["Report"]
        decide.assert_awaited_once_with(
            Comparison(original="great job", correction="the correction")
        )
        assert result["Flag"] == [
            {
                "Category": "Generic",
                "Id": 7,
                "Location": "Boost",
                "Reason": "boost exploded",
            }
        ]

    def testCorrectDoesNotRaiseWhenExplainerFails(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(
            category: str, rowId: int, statement: str, *, previous: str | None
        ) -> str:
            raise ValueError("explanation exploded")

        monkeypatch.setattr(harness.explainer, "explain", boom)

        result = harness.correct(dict(self.row))

        assert result["Prediction"] == "Sarcasm"
        assert result["Explanation"] is None
        assert result["Guidance"] is None
        assert result["Corrected"] == "Pending"
        assert result["Judge"] is None
        assert result["Report"] == "Pending"
        assert [flag["Location"] for flag in result["Flag"]] == ["Explanation"]
        assert "explanation exploded" in result["Flag"][0]["Reason"]

    def testCorrectDoesNotRaiseWhenGuidanceFails(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(
            category: str,
            rowId: int,
            statement: str,
            analysis: str,
            *,
            previous: str | None,
        ) -> str:
            raise ValueError("guidance exploded")

        monkeypatch.setattr(harness.guidance, "guide", boom)

        result = harness.correct(dict(self.row))

        assert result["Explanation"] == "the explanation"
        assert result["Guidance"] is None
        assert result["Corrected"] == "Pending"
        assert [flag["Location"] for flag in result["Flag"]] == ["Guidance"]
        assert "guidance exploded" in result["Flag"][0]["Reason"]

    def testCorrectAccumulatesMultipleFlags(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boomBoost(category: str, rowId: int):
            raise ValueError("boost exploded")

        def boomExplain(
            category: str, rowId: int, statement: str, *, previous: str | None
        ) -> str:
            raise ValueError("explanation exploded")

        monkeypatch.setattr(harness.boost, "predict", boomBoost)
        monkeypatch.setattr(harness.explainer, "explain", boomExplain)

        result = harness.correct(dict(self.row))

        assert [flag["Location"] for flag in result["Flag"]] == [
            "Boost",
            "Explanation",
        ]
        assert result["Guidance"] is None

    def testCorrectionReceivesPreviousStages(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def correct(
            category: str,
            rowId: int,
            statement: str,
            analysis: str,
            guidance: str,
            *,
            previous: str | None,
        ) -> str:
            assert (category, rowId, statement) == ("Generic", 7, "great job")
            assert analysis == "the explanation"
            assert guidance == "the guidance"

            return "literal rewrite"

        monkeypatch.setattr(harness.correction, "correct", correct)

        assert harness.correct(dict(self.row))["Corrected"] == "literal rewrite"

    def testCorrectDoesNotRaiseWhenCorrectionFails(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(
            category: str,
            rowId: int,
            statement: str,
            analysis: str,
            guidance: str,
            *,
            previous: str | None,
        ) -> str:
            raise ValueError("correction exploded")

        monkeypatch.setattr(harness.correction, "correct", boom)
        decide = AsyncMock()
        monkeypatch.setattr(harness.decider, "decide", decide)
        rank = AsyncMock(
            return_value=[
                Finding(
                    stage="Guidance",
                    code="Q057",
                    probability=0.78,
                    question=harness.ranker.options["Q057"],
                )
            ]
        )
        monkeypatch.setattr(harness.ranker, "review", rank)
        monkeypatch.setattr(
            harness.ranker,
            "select",
            AsyncMock(return_value={"Explainer": 0, "Guidance": 1}),
        )

        result = harness.correct(dict(self.row))

        assert result["Explanation"] == "the explanation"
        assert result["Guidance"] == "the guidance"
        assert result["Corrected"] == "Pending"
        assert result["Judge"] is None
        decide.assert_not_awaited()
        assert result["Report"] == "Pending"
        assert rank.await_args is not None
        assert rank.await_args.args[0].drafts == {
            "Explainer": "the explanation",
            "Guidance": "the guidance",
        }
        assert result["Flag"] == [
            {
                "Category": "Generic",
                "Id": 7,
                "Location": "Correction",
                "Reason": "correction exploded",
            }
        ]

    @pytest.mark.parametrize("stage", ["explain", "guide"])
    def testCorrectionSkippedWhenPrerequisiteFails(
        self,
        harness: Harness,
        monkeypatch: pytest.MonkeyPatch,
        stage: str,
    ) -> None:
        def boom(*args: Any, previous: str | None) -> str:
            raise ValueError("prerequisite failed")

        def unexpected(*args: Any, previous: str | None) -> str:
            pytest.fail(
                "Correction must not run without explanation and guidance"
            )

        agents = {
            "explain": harness.explainer,
            "guide": harness.guidance,
        }
        monkeypatch.setattr(agents[stage], stage, boom)
        monkeypatch.setattr(harness.correction, "correct", unexpected)

        assert harness.correct(dict(self.row))["Corrected"] == "Pending"

    def testCorrectWithoutFailuresHasNoFlag(self, harness: Harness) -> None:
        assert harness.correct(dict(self.row))["Flag"] is None

    def testFailedMessageEmittedViaReport(
        self, harness: Harness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages: list[str] = []
        harness.report = messages.append

        def boom(
            category: str,
            rowId: int,
            statement: str,
            analysis: str,
            *,
            previous: str | None,
        ) -> str:
            raise ValueError("guidance exploded")

        monkeypatch.setattr(harness.guidance, "guide", boom)

        harness.correct(dict(self.row))

        assert any(
            message.startswith("  Guidance failed: guidance exploded")
            for message in messages
        )

    def testProcessReportsProgress(self, harness: Harness) -> None:
        messages: list[str] = []
        harness.report = messages.append

        rows = [dict(self.row, Id=1), dict(self.row, Id=2)]
        harness.process(rows)

        starts = [
            message for message in messages if message.startswith("Processing")
        ]

        assert starts[0].startswith("Processing 1/2: Generic Id=1")
        assert starts[1].startswith("Processing 2/2: Generic Id=2")

    def testProcessPreservesOrder(self, harness: Harness) -> None:
        rows = [
            dict(self.row, Id=1),
            dict(self.row, Id=2),
            dict(self.row, Id=3),
        ]

        results = harness.process(rows)

        assert [result["Id"] for result in results] == [1, 2, 3]

    def testProcessEmpty(self, harness: Harness) -> None:
        assert harness.process([]) == []

    def testPendingConstant(self) -> None:
        assert Harness.pending == "Pending"

    def testBuildsRealDependencies(self, tmp_path: Path) -> None:
        Session().set(tmp_path / "session.db")

        instance = Harness(Path("Input/Sarcasm.db"))

        assert isinstance(instance.boost, Boost)
        assert isinstance(instance.explainer, Explainer)
        assert isinstance(instance.guidance, Guidance)
        assert isinstance(instance.correction, Correction)
        assert isinstance(instance.ranker, Ranker)
        assert isinstance(instance.decider, Decider)

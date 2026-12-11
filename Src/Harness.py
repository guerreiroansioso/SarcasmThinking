"""Generate and review agent results, then report on the whole run."""

import asyncio
import json
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal

from Agents.Boost import Boost
from Agents.Correction import Correction
from Agents.Decider import Comparison, Decider, Drafts, Stage
from Agents.Explainer import Explainer
from Agents.Guidance import Guidance
from Agents.Ranker import Ranker
from Messages import Messages
from Report import Report
from Session import Session

Selection = Stage | Literal["Decider"]


class Harness:
    pending: ClassVar[str] = Report.pending
    unavailable: ClassVar[str] = Report.unavailable
    columns: ClassVar[dict[Stage, str]] = {
        "Explainer": "Explanation",
        "Guidance": "Guidance",
        "Correction": "Corrected",
    }
    prerequisites: ClassVar[dict[Stage, list[str]]] = {
        "Explainer": [],
        "Guidance": ["Explanation"],
        "Correction": ["Explanation", "Guidance"],
    }
    retries: ClassVar[int] = 3

    def __init__(
        self,
        inputFile: str | Path | None = None,
        report: Callable[[str], None] | None = None,
    ) -> None:
        self.inputFile = inputFile
        self.boost = Boost(inputFile) if inputFile is not None else None
        self.report = report
        self.formatter = Report()
        stages = list(self.columns) if inputFile is not None else []

        for stage in stages:
            self.select(stage)

    @cached_property
    def explainer(self) -> Explainer:
        return Explainer(self.inputFile)

    @cached_property
    def guidance(self) -> Guidance:
        return Guidance(self.inputFile)

    @cached_property
    def correction(self) -> Correction:
        return Correction(self.inputFile)

    @cached_property
    def ranker(self) -> Ranker:
        return Ranker()

    @cached_property
    def decider(self) -> Decider:
        return Decider()

    def select(self, stage: Stage) -> Explainer | Guidance | Correction:
        match stage:
            case "Explainer":
                return self.explainer
            case "Guidance":
                return self.guidance
            case "Correction":
                return self.correction

    def status(self, message: str) -> None:
        if self.report is not None:
            self.report(message)

    def makeFlag(
        self,
        row: dict[str, Any],
        location: str,
        error: Exception,
    ) -> dict[str, Any]:
        if Session().provider.detect(error) is not None:
            raise error

        reason = str(error)
        self.status(
            Messages.output["Failed"].format(Location=location, Reason=reason)
        )

        return {
            "Category": row["Category"],
            "Id": row["Id"],
            "Location": location,
            "Reason": reason,
        }

    async def rank(self, drafts: Drafts | None) -> list[str]:
        return await self.ranker.evaluate(drafts) if drafts else []

    async def judge(self, comparison: Comparison | None) -> bool | None:
        return await self.decider.decide(comparison) if comparison else None

    def review(
        self,
        row: dict[str, Any],
        drafts: Drafts | None,
        flags: list[dict[str, Any]],
    ) -> list[str]:
        try:
            return asyncio.run(
                self.rank(drafts), loop_factory=asyncio.new_event_loop
            )
        except Exception as error:  # noqa: BLE001
            flags.append(self.makeFlag(row, "Ranker", error))
            return [f"Ranker: {self.unavailable}"]

    def decide(
        self,
        row: dict[str, Any],
        comparison: Comparison | None,
        flags: list[dict[str, Any]],
    ) -> None:
        self.clear(flags, "Decider")

        try:
            decision = asyncio.run(
                self.judge(comparison), loop_factory=asyncio.new_event_loop
            )
        except Exception as error:  # noqa: BLE001
            flags.append(self.makeFlag(row, "Decider", error))
        else:
            if decision is not None:
                row["Judge"] = "Yes" if decision else "No"

        self.status(Messages.output["ReviewDone"])

    def readRanking(
        self, row: dict[str, Any], report: str, fields: dict[str, str]
    ) -> list[str]:
        stale: list[Stage] = []
        changes = row.get("ChangedAfterReport", set())

        for stage, column in self.columns.items():
            draft = row[column]
            reviewed = fields.get(f"Ranker draft ({stage})", fields.get(stage))
            matches = (
                column not in changes
                if reviewed is None
                else reviewed == json.dumps(draft, ensure_ascii=False)
            )

            if not matches:
                stale.append(stage)

        ranking: list[str] = []

        for line in self.formatter.expandRanking(report):
            note = line.removeprefix("Ranker: ")

            if note == line:
                continue

            stage, _, _ = note.partition(" ")

            if stage in stale or (stage not in self.columns and stale):
                continue

            ranking.append(line)

        return ranking

    def confirmRanking(self, row: dict[str, Any]) -> bool:

        for column in self.columns.values():
            draft = row[column]

            if (
                not isinstance(draft, str)
                or not draft.strip()
                or draft == self.pending
            ):
                return False

        saved = row.get("Ranker")
        fields: dict[str, str] = {}

        if saved is not None:
            ranking = self.formatter.expandRanking(saved)
        else:
            report = self.formatter.latest(row["Report"])
            fields = self.formatter.read(report)
            ranking = self.readRanking(row, report, fields)

        covered: set[str] = set()
        staged = False
        legacy = False

        for line in ranking:
            note = line.removeprefix("Ranker: ")
            stage, _, detail = note.partition(" ")

            if stage in self.columns:
                staged = True
                count = detail.removeprefix("selected ").removesuffix(".")

                if detail.startswith("selected ") and count.isdecimal():
                    covered.add(stage)

            elif note.strip() and note not in [self.pending, self.unavailable]:
                legacy = True

        return (
            covered == self.columns.keys()
            if staged
            else legacy and "Scope" not in fields
        )

    def confirmDecision(self, row: dict[str, Any]) -> bool:
        latest = self.formatter.latest(row["Report"])
        fields = self.formatter.read(latest)

        if row["Judge"] not in ["Yes", "No"] or row["Judge"] != fields.get(
            "Judge"
        ):
            return False

        for label, column in self.formatter.fields:
            expected = self.formatter.render(row[column], column)

            if fields.get(label) != expected:
                return False

        saved = row.get("Ranker")

        if saved is not None and self.formatter.expandRanking(
            saved
        ) != self.readRanking(row, latest, fields):
            return False

        return self.findStaleCorrection(row, fields) is None

    def confirmAcceptance(self, row: dict[str, Any]) -> bool:
        return row.get("Judge") == "Yes" and self.confirmVerdict(row)

    def confirmVerdict(self, row: dict[str, Any]) -> bool:
        verdict = row.get("Judge")

        if verdict not in ["Yes", "No"]:
            return False

        fields = self.formatter.read(self.formatter.latest(row["Report"]))
        correction = fields.get("Judge draft", fields.get("Correction"))
        return (
            fields.get("Judge") == verdict
            and fields.get("Original")
            == json.dumps(row["Original"], ensure_ascii=False)
            and correction == json.dumps(row["Corrected"], ensure_ascii=False)
        )

    def extract(self, report: str | None, stage: Stage) -> str | None:
        notes: list[str] = []

        for line in self.formatter.expandRanking(self.formatter.latest(report)):
            label, separator, value = line.partition(": ")

            match label:
                case "Ranker" if value.startswith(f"{stage} "):
                    notes.append(line)
                case "Judge" if stage == "Correction" and value in [
                    "Yes",
                    "No",
                ]:
                    notes.append(line)
                case _ if label == f"{stage} (local check)" and separator:
                    notes.append(line)
                case _ if (
                    label == stage and separator and value != self.pending
                ):
                    notes.append(line)

        return "\n".join(notes) or None

    def prepareReport(self, row: dict[str, Any]) -> str | None:
        report = self.formatter.latest(row.get("Report"))

        if not report or report == self.pending:
            return None

        fields = self.formatter.read(report)

        if not all(label in fields for label, _ in self.formatter.fields):
            saved = row

            if self.findStaleCorrection(row, fields) is not None:
                saved = dict(row, Judge=None)

            snapshot = self.formatter.create(
                saved, self.readRanking(row, report, fields)
            )
            report = f"{report}\n\n{snapshot}"

        return self.formatter.redact(report)

    def collect(self, row: dict[str, Any]) -> Drafts | None:
        drafts: dict[Stage, str] = {}

        for writer, column in self.columns.items():
            value = row[column]

            if value is not None and (
                writer != "Correction" or value != self.pending
            ):
                drafts[writer] = value

        match row["Prediction"]:
            case "Sarcasm" | "Not sarcasm" as classification if drafts:
                return Drafts(
                    classification=classification,
                    statement=row["Original"],
                    drafts=drafts,
                )
            case _:
                return None

    def compare(self, row: dict[str, Any]) -> Comparison | None:
        corrected = row["Corrected"]

        if corrected and corrected.strip() and corrected != self.pending:
            return Comparison(original=row["Original"], correction=corrected)

        return None

    def clear(self, flags: list[dict[str, Any]], location: str) -> None:
        flags[:] = [flag for flag in flags if flag["Location"] != location]

    def write(
        self,
        row: dict[str, Any],
        stage: Stage,
        flags: list[dict[str, Any]],
        previous: str | None,
        *,
        stored: bool = False,
    ) -> None:
        column = self.columns[stage]
        self.clear(flags, column if stage == "Explainer" else stage)
        args = (row["Category"], row["Id"], row["Original"])
        options: dict[str, Any] = {"previous": previous}

        if stored:
            options["stored"] = (row["Prediction"], row["Probability"])

        try:
            match stage:
                case "Explainer":
                    output = self.explainer.explain(*args, **options)
                    message = "ExplainDone"
                case "Guidance":
                    output = self.guidance.guide(
                        *args, row["Explanation"], **options
                    )
                    message = "GuideDone"
                case "Correction":
                    output = self.correction.correct(
                        *args, row["Explanation"], row["Guidance"], **options
                    )
                    message = "CorrectDone"
        except Exception as error:  # noqa: BLE001
            location = column if stage == "Explainer" else stage
            flags.append(self.makeFlag(row, location, error))
            return

        row[column] = output
        self.status(Messages.output[message])

    def correct(
        self,
        row: dict[str, Any],
        index: int | None = None,
        total: int | None = None,
        *,
        loop: bool = False,
        checkpoint: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:

        if index is not None and total is not None:
            self.status(
                Messages.output["RowStart"].format(
                    index=index,
                    total=total,
                    Category=row["Category"],
                    Id=row["Id"],
                    Class=row["Class"],
                )
            )

        result = self.runRound(row, loop=loop, checkpoint=checkpoint)

        if checkpoint is not None:
            checkpoint(result)

        if not loop:
            return result

        for _ in range(self.retries):
            reviewed = (
                result["Judge"] in ["Yes", "No"]
                and not any(
                    flag["Location"] == "Decider"
                    for flag in result["Flag"] or []
                )
                and self.confirmRanking(result)
            )

            if not reviewed or not self.find(result):
                break

            result = self.runRound(result, loop=True, checkpoint=checkpoint)

            if checkpoint is not None:
                checkpoint(result)

        return result

    def runRound(
        self,
        row: dict[str, Any],
        *,
        loop: bool,
        checkpoint: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = dict(
            row,
            Explanation=None,
            Guidance=None,
            Corrected=self.pending,
            Prediction=None,
            Probability=None,
            Fold=None,
            Ranker=None,
            Judge=None,
            Report=self.formatter.latest(row.get("Report")) or self.pending,
        )
        flags: list[dict[str, Any]] = []
        previous: str | None = row.get("Report")
        reference = self.prepareReport(row) if loop else None

        if self.boost is not None:
            try:
                prediction = self.boost.predict(row["Category"], row["Id"])
                result["Prediction"] = prediction.label
                result["Probability"] = prediction.probability
                result["Fold"] = prediction.fold
                self.status(
                    Messages.output["BoostDone"].format(
                        Prediction=prediction.label,
                        Probability=prediction.probability,
                        Fold=prediction.fold,
                    )
                )
            except Exception as error:  # noqa: BLE001
                flags.append(self.makeFlag(row, "Boost", error))

        for stage, required in self.prerequisites.items():
            ready = all(result[column] is not None for column in required)

            if ready:
                feedback = reference if loop else self.extract(previous, stage)
                self.write(
                    result,
                    stage,
                    flags,
                    feedback,
                    stored=loop,
                )

        ranking = self.review(result, self.collect(result), flags)

        if ranking and not any(flag["Location"] == "Ranker" for flag in flags):
            result["Ranker"] = self.formatter.indentRanking(ranking)

        comparison = self.compare(result)
        result["Flag"] = list(flags) or None

        if comparison is None:
            self.status(Messages.output["ReviewDone"])
            return result

        if result["Corrected"] == row.get("Corrected") and self.confirmVerdict(
            row
        ):
            result["Judge"] = row["Judge"]

        result["Report"] = self.formatter.create(result, ranking)
        accepted = loop and result["Judge"] == "Yes"

        if accepted:
            self.status(Messages.output["ReviewDone"])
            return result

        if checkpoint is not None:
            checkpoint(dict(result))

        self.decide(result, comparison, flags)
        result["Flag"] = flags or None
        result["Report"] = self.formatter.create(result, ranking)

        return result

    def collectErrors(
        self, ranking: list[str], judge: str | None
    ) -> dict[Stage, list[str]]:
        errors: dict[Stage, list[str]] = {}

        for stage in self.columns:
            prefix = f"Ranker: {stage} "
            findings: list[str] = []

            for note in ranking:
                detail = note.removeprefix(prefix)
                rank, separator, _ = detail.partition(". ")

                if detail != note and separator and rank.isdecimal():
                    findings.append(note)

            if stage == "Correction" and judge == "No":
                findings.append("Judge: No")

            if findings:
                errors[stage] = findings

        return errors

    def find(self, row: dict[str, Any]) -> dict[Stage, list[str]]:
        report = self.formatter.latest(row.get("Report"))
        fields = self.formatter.read(report)
        ranking = self.readRanking(row, report, fields)
        judged = self.findStaleCorrection(row, fields)
        judge = row["Judge"]

        if judged is not None or judge != fields.get("Judge"):
            judge = None

        return self.collectErrors(ranking, judge)

    def findStaleCorrection(
        self, row: dict[str, Any], fields: dict[str, str]
    ) -> str | None:
        reviewed = fields.get("Judge draft", fields.get("Correction"))
        corrected = json.dumps(row["Corrected"], ensure_ascii=False)

        if row["Judge"] is not None and reviewed != corrected:
            return reviewed

        return None

    def selectRepeats(
        self, rows: list[dict[str, Any]], selection: Selection
    ) -> list[dict[str, Any]]:
        if selection == "Decider":
            return [row for row in rows if not self.confirmAcceptance(row)]

        column = self.columns[selection]
        eligible: list[dict[str, Any]] = []

        for row in rows:
            draft = row[column]

            if (
                isinstance(draft, str)
                and draft.strip()
                and draft != self.pending
                and selection in self.find(row)
            ):
                eligible.append(row)

        return eligible

    def isolate(
        self,
        row: dict[str, Any],
        selection: Selection,
    ) -> dict[str, Any]:
        result = dict(row)
        flags = list(row.get("Flag") or [])

        match selection:
            case "Decider":
                self.finalize(result, flags)
            case stage:
                feedback = self.prepareReport(row)
                self.write(result, stage, flags, feedback, stored=True)

        result["Flag"] = flags or None
        return result

    def finalize(
        self, result: dict[str, Any], flags: list[dict[str, Any]]
    ) -> None:
        ranking = self.collectRanking(result)
        self.decide(result, self.compare(result), flags)
        result["Report"] = self.formatter.create(result, ranking)

    def snapshot(self, result: dict[str, Any]) -> None:
        if not self.confirmVerdict(result):
            result["Judge"] = None

        result["Report"] = self.formatter.create(
            result, self.collectRanking(result)
        )

    def collectRanking(self, result: dict[str, Any]) -> list[str]:
        saved = result.get("Ranker")

        if saved is not None:
            return self.formatter.expandRanking(saved)

        latest = self.formatter.latest(result["Report"])
        return self.readRanking(result, latest, self.formatter.read(latest))

    def process(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []

        for index, row in enumerate(rows, start=1):
            results.append(self.correct(row, index=index, total=len(rows)))

        return results

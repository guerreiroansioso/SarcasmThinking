"""Tests for the CLI runner in Run.py (no LLM calls)."""

import json
import re
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, override
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
import typer
from pydantic_ai import Agent, models
from Tests.BoostCases import makeQuestionary
from Tests.ResultsCases import makeResult
from typer.testing import CliRunner

from Agents.Boost import Boost
from Agents.Decider import Comparison, Decider, Drafts
from Agents.Ranker import Finding, Ranker
from Database.Flag import Flag
from Database.Results import Results
from Provider import Client, ConnectionFailure, Provider
from Report import Report
from Session import Session

root = Path(__file__).resolve().parents[1]

if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import Run


def makeDb(path: Path, rows: int, className: str = "Sarcasm") -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE Generic ("
            "Id INTEGER PRIMARY KEY, "
            "Class TEXT NOT NULL, "
            "Text TEXT NOT NULL)"
        )

        for index in range(rows):
            connection.execute(
                "INSERT INTO Generic (Id, Class, Text) VALUES (?, ?, ?)",
                (index + 1, className, f"text {index + 1}"),
            )

    return path


def makeMixedDb(path: Path, rowsPerClass: int) -> Path:
    with sqlite3.connect(path) as connection:
        for table in ("Generic", "Hyperbole", "Rhetorical"):
            connection.execute(
                f'CREATE TABLE "{table}" ('
                "Id INTEGER PRIMARY KEY, "
                "Class TEXT NOT NULL, "
                "Text TEXT NOT NULL)"
            )

            for index in range(rowsPerClass):
                for className in ("Sarc", "Notsarc"):
                    offset = 0 if className == "Sarc" else rowsPerClass

                    connection.execute(
                        f'INSERT INTO "{table}" (Id, Class, Text) '
                        "VALUES (?, ?, ?)",
                        (
                            offset + index + 1,
                            className,
                            f"{className} text {index + 1}",
                        ),
                    )

    return path


class RunCases:
    @pytest.mark.parametrize("single", [False, True])
    @pytest.mark.parametrize("key", [None, "remote-test-key"])
    def testRemoteAvailableInBothModes(
        self,
        single: bool,
        key: str | None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "session.db"
        remote = "http://192.0.2.10:8080/api"
        monkeypatch.setenv("REMOTE_API_KEY", "")
        dotenv = tmp_path / ".env"
        dotenv.write_text("REMOTE_API_KEY=dotenv-key\n", encoding="utf-8")
        Run.load_dotenv(dotenv, override=True)
        process = Mock(return_value=[])
        execute = Mock(return_value=("New correction.",))
        monkeypatch.setattr(Run.Runner, "process", process)
        monkeypatch.setattr(Run.Runner, "execute", execute)
        options = ["--remote", remote]

        if key is not None:
            options += ["--remote-key", key]

        if single:
            Results(path).save([makeResult()])
            options += ["--agent", "Correction", "--session", str(path)]
        else:
            inputFile = makeDb(tmp_path / "input.db", 1)
            options += ["--input", str(inputFile), "--out", str(path)]

        outcome = CliRunner().invoke(Run.app, options)

        assert outcome.exit_code == 0, outcome.exception
        provider = Session().provider
        assert provider.remote == remote
        assert provider.connect() == (f"{remote}/v1", key or "dotenv-key")

        if single:
            execute.assert_called_once()
            assert Results(path).load()[0]["Corrected"] == "New correction."
        else:
            process.assert_called_once()

    @pytest.mark.parametrize(
        "remote",
        [
            "192.0.2.10:8080",
            "ftp://192.0.2.10",
            "http:///api",
            "http://192.0.2.10:65536",
            "https://user:password@192.0.2.10",
            "https://192.0.2.10/api?key=secret",
            "https://192.0.2.10/api#fragment",
        ],
    )
    def testRemoteRejectsInvalidUrls(
        self, remote: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        start = Mock()
        monkeypatch.setattr(Run.Runner, "run", start)
        outcome = CliRunner().invoke(Run.app, ["--remote", remote])

        assert outcome.exit_code == 2, outcome.exception
        assert "PR002" in outcome.output
        assert remote not in outcome.output
        start.assert_not_called()

    @pytest.mark.parametrize(
        "options",
        [
            ["--remote-key", "unused-key"],
            ["--remote", "https://192.0.2.10/api", "--remote-key", ""],
            ["--remote", "https://192.0.2.10/api", "--remote-key", "key value"],
        ],
    )
    def testRemoteRejectsInvalidKeyOptions(
        self, options: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        start = Mock()
        monkeypatch.setattr(Run.Runner, "run", start)
        outcome = CliRunner().invoke(Run.app, options)

        assert outcome.exit_code == 2, outcome.exception
        assert "Provide a nonempty API key" in outcome.output
        start.assert_not_called()

    def testInvalidRemoteEnvKeyOnlyAffectsRemoteRuns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invalid = "invalid example key"
        monkeypatch.setenv("REMOTE_API_KEY", invalid)
        start = Mock()
        monkeypatch.setattr(Run.Runner, "run", start)
        cli = CliRunner()

        remote = cli.invoke(Run.app, ["--remote", "https://192.0.2.10/api"])
        assert remote.exit_code == 2, remote.exception
        assert "PR003" in remote.output
        assert invalid not in remote.output
        start.assert_not_called()

        public = cli.invoke(Run.app, [])
        assert public.exit_code == 0, public.exception
        start.assert_called_once()

    def testRunConfiguresProviderBeforeProcessing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = makeDb(tmp_path / "input.db", 1)
        out = tmp_path / "result.db"
        runner = Run.Runner(
            path,
            None,
            out,
            False,
        )

        def process(
            self: Run.Runner,
            rows: list[dict[str, Any]],
            inputFile: Path,
            path: Path,
        ) -> list[dict[str, Any]]:
            assert Session().provider is runner.provider
            assert Session().get() == out

            return rows

        monkeypatch.setattr(Run.Runner, "process", process)
        runner.run()

    def testMakeIdProducesEightLowercaseAlnum(self) -> None:
        runner = Run.Runner(None, None, None, False)

        assert re.fullmatch(r"[a-z0-9]{8}", runner.sessionId)

    def testMakeIdDiffersBetweenRunners(self) -> None:
        first = Run.Runner(None, None, None, False)
        second = Run.Runner(None, None, None, False)

        assert first.sessionId != second.sessionId

    def testFindWithExplicitFile(self, tmp_path: Path) -> None:
        path = makeDb(tmp_path / "input.db", 1)
        runner = Run.Runner(path, None, None, False)

        assert runner.find() == path

    def testFindWithMissingExplicitFileFails(self, tmp_path: Path) -> None:
        runner = Run.Runner(tmp_path / "missing.db", None, None, False)

        with pytest.raises(typer.BadParameter):
            runner.find()

    def testFindWithoutInputReturnsSingleCandidate(self) -> None:
        runner = Run.Runner(None, None, None, False)

        found = runner.find()

        assert found == Path("Input/Sarcasm.db")

    def testFindWithoutInputAndSeveralCandidatesFails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        realGlob = Path.glob

        def fakeGlob(self: Path, pattern: str):
            if str(self) == "Input":
                return iter([Path("Input/a.db"), Path("Input/b.db")])

            return realGlob(self, pattern)

        monkeypatch.setattr(Path, "glob", fakeGlob)
        runner = Run.Runner(None, None, None, False)

        with pytest.raises(typer.Exit):
            runner.find()

    def testLoadSelectsFourPerClassPerTableOnDryRun(
        self, tmp_path: Path
    ) -> None:
        path = makeMixedDb(tmp_path / "input.db", 6)
        runner = Run.Runner(path, None, None, True)

        rows = runner.load(path)

        assert len(rows) == 24

        counts: dict[tuple[str, str], int] = {}

        for row in rows:
            key = (row["Category"], row["Class"])
            counts[key] = counts.get(key, 0) + 1

        for table in ("Generic", "Hyperbole", "Rhetorical"):
            for className in ("Sarc", "Notsarc"):
                assert counts[(table, className)] == 4

    def testLoadDryRunIgnoresExplicitMax(self, tmp_path: Path) -> None:
        path = makeMixedDb(tmp_path / "input.db", 6)
        runner = Run.Runner(path, 2, None, True)

        assert len(runner.load(path)) == 24

    def testLoadDryRunUsesAvailableRowsWhenClassIsSparse(
        self, tmp_path: Path
    ) -> None:
        path = makeMixedDb(tmp_path / "input.db", 2)
        runner = Run.Runner(path, None, None, True)

        rows = runner.load(path)

        assert len(rows) == 12

    def testLoadRespectsExplicitMax(self, tmp_path: Path) -> None:
        path = makeDb(tmp_path / "input.db", 5)
        runner = Run.Runner(path, 3, None, False)

        assert len(runner.load(path)) == 3

    def testLoadWithoutMaxReadsEverything(self, tmp_path: Path) -> None:
        path = makeDb(tmp_path / "input.db", 5)
        runner = Run.Runner(path, None, None, False)

        assert len(runner.load(path)) == 5

    def testLoadEmptyDatabaseExits(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.db"

        with sqlite3.connect(path):
            pass

        runner = Run.Runner(path, None, None, False)

        with pytest.raises(typer.Exit):
            runner.load(path)

    def testMakeDefaultsToSessionOutPath(self) -> None:
        runner = Run.Runner(None, None, None, False)

        assert runner.make() == Path("Out") / f"{runner.sessionId}.db"

    def testMakeHonoursExplicitOut(self, tmp_path: Path) -> None:
        out = tmp_path / "custom.db"
        runner = Run.Runner(None, None, out, False)

        assert runner.make() == out

    def testMakeDryRunPrefixesSessionId(self) -> None:
        runner = Run.Runner(None, None, None, True)

        assert runner.make() == Path("Out") / f"Dry-{runner.sessionId}.db"

    def testMakeDryRunIgnoresExplicitOut(self, tmp_path: Path) -> None:
        out = tmp_path / "custom.db"
        runner = Run.Runner(None, None, out, True)

        assert runner.make() == Path("Out") / f"Dry-{runner.sessionId}.db"

    def testProcessSavesRowsImmediately(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeHarness(Run.Harness):
            def __init__(self, inputFile: Path, report: Any = None) -> None:
                super().__init__(report=report)
                self.calls = 0

            @override
            def correct(
                self,
                row: dict[str, Any],
                index: int | None = None,
                total: int | None = None,
                *,
                loop: bool = False,
                checkpoint: Any = None,
            ) -> dict[str, Any]:
                self.calls += 1
                result = dict(row)
                result.update(
                    {
                        "Guidance": "g",
                        "Prediction": "Sarcasm",
                        "Probability": 0.8,
                        "Fold": 1,
                        "Report": "Pending",
                        "Judge": "Yes" if self.calls == 1 else "No",
                    }
                )

                if self.calls == 3:
                    raise RuntimeError("boom")

                return result

        monkeypatch.setattr(Run, "Harness", FakeHarness)
        rows = [
            {
                "Category": "Generic",
                "Id": index,
                "Class": "Sarcasm",
                "Original": f"text {index}",
                "Explanation": "e",
                "Guidance": "g",
                "Corrected": "Pending",
                "Prediction": "Sarcasm",
                "Probability": 0.8,
                "Fold": 1,
                "Report": "Pending",
            }
            for index in range(1, 4)
        ]
        path = tmp_path / "results.db"
        runner = Run.Runner(None, None, None, False, False)

        runner.process(rows, Path("ignored.db"), path)

        with sqlite3.connect(path) as connection:
            stored = connection.execute(
                "SELECT Id, Judge FROM Results ORDER BY Id"
            ).fetchall()
            flags = connection.execute(
                "SELECT Id, Location, Reason FROM Flag"
            ).fetchall()

        assert stored == [(1, "Yes"), (2, "No"), (3, None)]
        assert flags == [(3, "Pipeline", "boom")]
        report = Results(path).load()[2]["Report"]
        assert report == "Pending"

    def testSaveWritesResultsDatabase(self, tmp_path: Path) -> None:
        runner = Run.Runner(None, None, None, False)
        path = tmp_path / "nested" / "results.db"
        rows: list[dict[str, Any]] = [
            {
                "Category": "Generic",
                "Id": 1,
                "Class": "Sarcasm",
                "Original": "great job",
                "Explanation": "e",
                "Guidance": "g\n\n1. item",
                "Corrected": "Pending",
                "Prediction": "Sarcasm",
                "Probability": 0.8,
                "Fold": 4,
                "Report": "Pending",
                "Judge": None,
            }
        ]

        runner.save(rows, path)

        with sqlite3.connect(path) as connection:
            row = connection.execute(
                "SELECT Prediction, Guidance FROM Results"
            ).fetchone()

        assert row[0] == "Sarcasm"
        assert row[1] == "g\n1. item"

    workers: ClassVar[dict[Run.AgentName, type[Run.Worker | Decider]]] = {
        Run.AgentName.Explainer: Run.Explainer,
        Run.AgentName.Guidance: Run.Guidance,
        Run.AgentName.Correction: Run.Correction,
        Run.AgentName.Ranker: Run.Ranker,
        Run.AgentName.Decider: Decider,
    }

    def isolate(
        self,
        agent: Run.AgentName,
        monkeypatch: pytest.MonkeyPatch,
        *,
        allowBoost: bool = False,
    ) -> None:
        for name, worker in self.workers.items():
            if name != agent:
                monkeypatch.setattr(
                    worker, "__init__", Mock(side_effect=AssertionError(name))
                )

        if not allowBoost:
            monkeypatch.setattr(
                Boost, "__init__", Mock(side_effect=AssertionError("Boost"))
            )

    @pytest.mark.parametrize("dry", [False, True])
    def testExplainerStartsNewSession(
        self, dry: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("REMOTE_API_KEY", raising=False)
        Path("Input").mkdir()
        path = makeDb(Path("Input/Sarcasm.db"), 6, "Sarc")
        features = [("Generic", rowId, 3) for rowId in range(1, 7)]
        makeQuestionary(path, features)
        remote = "https://192.0.2.10/v1"
        options = ["--agent", "Explainer", "--remote", remote]
        options += ["--dry-run"] if dry else ["--max", "2"]
        count = 4 if dry else 2
        self.isolate(Run.AgentName.Explainer, monkeypatch, allowBoost=True)
        calls: list[int] = []

        def run(
            self: Agent[Any, Any], prompt: str, *, deps: Any
        ) -> SimpleNamespace:
            assert Session().provider.remote == remote
            rows = Results(Session().get()).load()
            assert len(rows) == count
            stored = next(row for row in rows if row["Id"] == deps.rowId)
            assert stored["Prediction"] == deps.classification
            assert stored["Probability"] == deps.probability
            assert f"Classification: {deps.classification}" in prompt
            assert f"Statement: text {deps.rowId}" in prompt
            calls.append(deps.rowId)
            return SimpleNamespace(output="New explanation.")

        monkeypatch.setattr(Agent, "run_sync", run)
        outcome = CliRunner().invoke(Run.app, options)

        assert outcome.exit_code == 0, outcome.exception
        output = Session().get()
        assert output.parent == Path("Out")
        assert output.name.startswith("Dry-") is dry
        rows = Results(output).load()
        assert sorted(calls) == [row["Id"] for row in rows]
        assert len(calls) == count

        for row in rows:
            assert (
                row["Explanation"] == f"{row['Prediction']}: New explanation."
            )
            assert row["Fold"] == 3
            assert row["Guidance"] is None
            assert row["Corrected"] == "Pending"
            assert row["Report"] == "Pending"
            assert row["Judge"] is None

    def testExplainerDoesNotStartWithoutFeaturesForEveryRow(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputFile = makeDb(tmp_path / "source.db", 2)
        makeQuestionary(inputFile, [("Generic", 1, 1)])
        output = tmp_path / "results.db"
        select = Mock(side_effect=AssertionError("Agent instantiated"))
        monkeypatch.setattr(Run.Runner, "select", select)
        options = ["--agent", "Explainer", "--input", str(inputFile)]

        outcome = CliRunner().invoke(Run.app, [*options, "--out", str(output)])

        assert outcome.exit_code == 2, outcome.exception
        assert "Generic Id=2" in outcome.output
        assert "BO001" in outcome.output
        assert not output.exists()
        select.assert_not_called()

    def testExplainerDoesNotAppendToAnExistingOutput(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = makeDb(tmp_path / "source.db", 1)
        output = tmp_path / "results.db"
        Results(output).save([makeResult()])
        original = output.read_bytes()
        select = Mock(side_effect=AssertionError("Agent instantiated"))
        monkeypatch.setattr(Run.Runner, "select", select)
        options = ["--agent", "Explainer", "--input", str(path)]

        outcome = CliRunner().invoke(Run.app, [*options, "--out", str(output)])

        assert outcome.exit_code == 2, outcome.exception
        assert "already exists" in outcome.output
        assert output.read_bytes() == original
        select.assert_not_called()

    def invoke(self, path: Path, agent: str, *options: str) -> Any:
        return CliRunner().invoke(
            Run.app, ["--session", str(path), "--agent", agent, *options]
        )

    def testExplainerResumesOnlyUnfinishedRows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(Id=1, Explanation="Keep saved explanation."),
                makeResult(Id=2, Explanation=None),
                makeResult(Id=3, Explanation=" "),
                makeResult(Id=4, Explanation="Pending"),
            ]
        )
        flag = {"Category": "Generic", "Reason": "Previous failure"}
        flags = Flag(path)
        flags.save(
            [
                dict(flag, Id=1, Location="Guidance"),
                dict(flag, Id=1, Location="Explanation"),
                dict(flag, Id=2, Location="Explanation"),
            ]
        )
        self.isolate(Run.AgentName.Explainer, monkeypatch)
        run = Mock(return_value=SimpleNamespace(output="New draft."))
        monkeypatch.setattr(Agent, "run_sync", run)

        outcome = self.invoke(path.with_suffix(""), "Explainer")

        assert outcome.exit_code == 0, outcome.exception
        assert "1/4 complete, 1 failed, 2 not yet processed" in outcome.output
        assert "3 row(s) to process" in outcome.output
        assert [call.kwargs["deps"].rowId for call in run.call_args_list] == [
            2,
            3,
            4,
        ]
        assert [row["Explanation"] for row in results.load()] == [
            "Keep saved explanation.",
            "Sarcasm: New draft.",
            "Sarcasm: New draft.",
            "Sarcasm: New draft.",
        ]
        assert flags.load("Explanation") == {("Generic", 1)}
        assert flags.load("Guidance") == {("Generic", 1)}
        assert not path.with_suffix("").exists()

    def testExplainerDoesNotOpenCompletedSessionForWriting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        Results(path).save([makeResult()])
        original = path.read_bytes()
        select = Mock(side_effect=AssertionError("Agent instantiated"))
        monkeypatch.setattr(Run.Runner, "select", select)

        outcome = self.invoke(path, "Explainer")

        assert outcome.exit_code == 0, outcome.exception
        assert "1/1 complete" in outcome.output
        assert "No rows processed" in outcome.output
        assert path.read_bytes() == original
        select.assert_not_called()

    @pytest.mark.parametrize(
        ("agent", "saved", "failed", "pending", "output"),
        [
            (
                "Guidance",
                {"Guidance": "Saved"},
                {"Guidance": ""},
                {"Guidance": None},
                ("New",),
            ),
            (
                "Correction",
                {"Corrected": "Saved"},
                {"Corrected": "Pending"},
                {"Corrected": None},
                ("New",),
            ),
            (
                "Ranker",
                {"Report": "Ranker: No priority fixes identified."},
                {"Report": "Ranker: Unavailable\nDecider: No issues."},
                {"Report": "Decider: No issues."},
                ("Ranker: No problems identified.",),
            ),
            (
                "Decider",
                {"Judge": "No"},
                {"Report": "Ranker: No changes.", "Judge": None},
                {"Report": "Ranker: No problems identified.", "Judge": None},
                ("Yes",),
            ),
        ],
    )
    def testRemainingAgentsResumeOnlyUnfinishedRows(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: str,
        saved: dict[str, str],
        failed: dict[str, str],
        pending: dict[str, str | None],
        output: tuple[str, ...],
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        defaults = makeResult(Corrected="Draft")
        completed = dict(defaults, Id=1, Original=None) | saved

        if agent == "Decider":
            completed["Original"] = defaults["Original"]
            completed["Report"] = Report().create(completed, [])

        results.save(
            [
                completed,
                dict(defaults, Id=2) | failed,
                dict(defaults, Id=3) | pending,
            ]
        )
        original = results.load()[0]
        flags = Flag(path)
        flags.save(
            [
                {
                    "Category": "Generic",
                    "Id": 2,
                    "Location": agent,
                    "Reason": "Old",
                }
            ]
        )
        execute = Mock(return_value=output)
        decide = AsyncMock(return_value=True)
        monkeypatch.setattr(Run.Runner, "execute", execute)
        monkeypatch.setattr(Decider, "decide", decide)

        outcome = self.invoke(path, agent)

        assert outcome.exit_code == 0, outcome.exception
        assert "1/3 complete, 1 failed, 1 not yet processed" in outcome.output
        assert "2 row(s) to process" in outcome.output
        if agent == "Decider":
            assert decide.await_count == 2
        else:
            assert [call.args[1]["Id"] for call in execute.call_args_list] == [
                2,
                3,
            ]

        assert results.load()[0] == original
        assert not flags.load(agent)

        if agent == "Ranker":
            assert output[0] not in outcome.output
            assert [row["Ranker"] for row in results.load()[1:]] == [
                output[0],
                output[0],
            ]

        stored = path.read_bytes()
        select = Mock(side_effect=AssertionError("Agent instantiated"))
        monkeypatch.setattr(Run.Runner, "select", select)
        outcome = self.invoke(path, agent)

        assert outcome.exit_code == 0, outcome.exception
        assert "3/3 complete" in outcome.output
        assert path.read_bytes() == stored
        select.assert_not_called()

    @pytest.mark.parametrize("failures", [2, 3])
    def testExplainerRetriesConnectionBeforeStoppingOrContinuing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failures: int,
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(Id=1),
                makeResult(Id=2, Explanation=None),
                makeResult(Id=3, Explanation=None),
            ]
        )
        original = results.load()
        requests: list[httpx2.Request] = []
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)

            if len(requests) <= failures:
                raise httpx2.ConnectError("Offline")

            return httpx2.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "model": Provider.defaultModel,
                    "created": 0,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "New explanation.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        client = Client(transport=httpx2.MockTransport(respond))
        monkeypatch.setattr(Provider, "makeClient", Mock(return_value=client))
        outcome = CliRunner().invoke(
            Run.app,
            [
                "--agent",
                "Explainer",
                "--session",
                str(path),
                "--remote",
                "http://192.0.2.10/v1",
            ],
        )

        if failures == 3:
            assert outcome.exit_code == 1, outcome.exception
            assert "Could not connect" in outcome.output
            assert "without flagging" in outcome.output
            assert len(requests) == 3
            assert results.load() == original
            assert client.is_closed
        else:
            assert outcome.exit_code == 0, outcome.exception
            assert len(requests) == 4
            assert results.load()[0] == original[0]
            assert all(
                row["Explanation"] == "Sarcasm: New explanation."
                for row in results.load()[1:]
            )

        assert not Flag(path).load("Explanation")

    @pytest.mark.parametrize("stage", ["Explanation", "Decider"])
    def testPipelineStopsWithoutFlaggingOutage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
    ) -> None:
        path = tmp_path / "session.db"
        inputFile = makeDb(tmp_path / "input.db", 3)
        makeQuestionary(
            inputFile, [("Generic", 1, 2), ("Generic", 2, 2), ("Generic", 3, 2)]
        )
        explain = Mock(return_value="Saved explanation.")
        judge = AsyncMock(return_value=True)
        outage = ConnectionFailure("Disconnected")

        if stage == "Decider":
            judge.side_effect = [True, outage]
        else:
            explain.side_effect = ["Saved explanation.", outage]

        monkeypatch.setattr(Run.Explainer, "explain", explain)
        monkeypatch.setattr(
            Run.Guidance, "guide", Mock(return_value="Guidance.")
        )
        monkeypatch.setattr(
            Run.Correction, "correct", Mock(return_value="Correction.")
        )
        monkeypatch.setattr(Run.Ranker, "review", AsyncMock(return_value=[]))
        monkeypatch.setattr(Decider, "decide", judge)

        outcome = CliRunner().invoke(
            Run.app, ["--input", str(inputFile), "--out", str(path)]
        )

        assert outcome.exit_code == 1, outcome.exception
        assert "Run stopped" in outcome.output
        assert explain.call_count == 2
        rows = Results(path).load()
        assert [row["Id"] for row in rows] == (
            [1, 2] if stage == "Decider" else [1]
        )
        assert 'Explainer: "Saved explanation."' in rows[0]["Report"]
        assert 'Correction: "Correction."' in rows[0]["Report"]
        assert "Judge: Yes" in rows[0]["Report"]

        if stage == "Decider":
            assert rows[1]["Judge"] is None
            ranking = Report().expandRanking(rows[1]["Ranker"])
            assert rows[1]["Report"] == Report().create(rows[1], ranking)
            assert "Correction selected 0." in rows[1]["Report"]

        assert not Flag(path).load("Explanation")
        assert not Flag(path).load("Decider")
        assert not Flag(path).load("Pipeline")

    @pytest.mark.parametrize("outage", [False, True])
    def testLoopSavesOnlyTheLastCompletedAttempt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outage: bool
    ) -> None:
        path = tmp_path / "session.db"
        inputFile = makeDb(tmp_path / "input.db", 2)
        makeQuestionary(inputFile, [("Generic", 1, 2), ("Generic", 2, 2)])
        explain = Mock(return_value="Explanation.")
        monkeypatch.setattr(Run.Explainer, "explain", explain)
        monkeypatch.setattr(
            Run.Guidance, "guide", Mock(return_value="Guidance.")
        )
        monkeypatch.setattr(
            Run.Correction,
            "correct",
            Mock(
                side_effect=[
                    "Accepted.",
                    "Correction.",
                    ConnectionFailure("Disconnected") if outage else "Revised.",
                ]
            ),
        )
        monkeypatch.setattr(Run.Ranker, "review", AsyncMock(return_value=[]))
        monkeypatch.setattr(
            Decider, "decide", AsyncMock(side_effect=[True, False, True])
        )

        outcome = CliRunner().invoke(
            Run.app, ["--input", str(inputFile), "--out", str(path), "--loop"]
        )

        assert outcome.exit_code == int(outage), outcome.exception
        first, row = Results(path).load()
        assert [call.args[1] for call in explain.call_args_list] == [1, 2, 2]
        assert first["Judge"] == "Yes"
        assert Report.separator not in first["Report"]
        assert Report.separator not in row["Report"]
        assert not Flag(path).find(row)

        if outage:
            assert "Run stopped" in outcome.output
            assert row["Corrected"] == "Correction."
            assert row["Judge"] == "No"
            assert 'Correction: "Correction."' in row["Report"]
            assert "Judge: No" in row["Report"]
        else:
            assert row["Corrected"] == "Revised."
            assert row["Judge"] == "Yes"
            assert 'Correction: "Revised."' in row["Report"]
            assert 'Correction: "Correction."' not in row["Report"]
            assert "Judge: No" not in row["Report"]

    def testIsolatedLoopResumesOnlyRequestedDraftWithSavedFinding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        finding = "Ranker: Guidance 1. [priority 80.0%] (Q001) Focus issue?"
        pending = makeResult(
            Id=2,
            Class="REFERENCE_LABEL",
            Guidance="Saved guidance.",
            Corrected="Saved correction.",
            Judge="No",
        )
        formatter = Report()
        earlier = formatter.create(
            dict(pending, Guidance="Older guidance."), []
        )
        latest = (
            formatter.create(pending, [finding])
            + '\nClass: "REFERENCE_LABEL"\nFailure (Ranker): "BACKEND_DETAILS"'
        )
        report = Report.separator.join([earlier, latest])
        results.save(
            [
                makeResult(Id=1, Corrected="Saved correction.", Judge="No"),
                dict(pending, Report=report),
            ]
        )
        first, second = results.load()
        explain = Mock()
        guide = Mock(return_value="Revised guidance.")
        correct = Mock()
        rank = AsyncMock(return_value=["Ranker: Guidance selected 0."])
        judge = AsyncMock()
        monkeypatch.setattr(Run.Explainer, "explain", explain)
        monkeypatch.setattr(Run.Guidance, "guide", guide)
        monkeypatch.setattr(Run.Correction, "correct", correct)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)
        monkeypatch.setattr(Decider, "decide", judge)

        outcome = self.invoke(path, "Guidance", "--loop")

        assert outcome.exit_code == 0, outcome.exception
        saved, revised = results.load()
        assert saved == first
        assert revised["Guidance"] == "Revised guidance."
        assert revised["Corrected"] == second["Corrected"]
        assert revised["Judge"] == "No"
        assert revised["Report"] == report
        assert guide.call_args.kwargs["previous"] == latest.replace(
            'Class: "REFERENCE_LABEL"', "Class: Withheld"
        ).replace(
            'Failure (Ranker): "BACKEND_DETAILS"', "Failure (Ranker): Withheld"
        )
        guide.assert_called_once()
        explain.assert_not_called()
        correct.assert_not_called()
        rank.assert_not_awaited()
        judge.assert_not_awaited()

        outcome = self.invoke(path, "Guidance", "--loop")

        assert outcome.exit_code == 0, outcome.exception
        guide.assert_called_once()

    @pytest.mark.parametrize("force", [False, True])
    def testSelectedCorrectionOnlyRepeatsRowsWithReportFeedback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        rejected = 'Harness: Report\nCorrection: "Rejected."\nJudge: No'
        results.save(
            [
                makeResult(
                    Id=4, Corrected="Rejected.", Report=rejected, Judge="No"
                ),
                makeResult(Id=1, Corrected="Rejected.", Judge="No"),
                makeResult(Id=2, Guidance=None, Corrected=None),
                makeResult(
                    Id=3, Corrected="Rejected.", Report=rejected, Judge="No"
                ),
            ]
        )
        before = results.load()
        correct = Mock(return_value="Rejected.")
        rank = AsyncMock()
        judge = AsyncMock()
        monkeypatch.setattr(Run.Correction, "correct", correct)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)
        monkeypatch.setattr(Decider, "decide", judge)

        options = ["--loop", "--force"] if force else ["--loop"]
        outcome = self.invoke(path, "Correction", *options)

        assert outcome.exit_code == 0, outcome.exception
        assert "2/4 row(s) have actionable report feedback" in outcome.output
        assert [call.args[1] for call in correct.call_args_list] == [3, 4]
        assert results.load()[:2] == before[:2]
        assert "Judge: No" in correct.call_args.kwargs["previous"]
        rank.assert_not_awaited()
        judge.assert_not_awaited()

    def testLoopDeciderRecordsVerdictWithoutCallingWriters(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [makeResult(Corrected="Saved correction.", Prediction=None)]
        )
        original = results.load()[0]
        correct = Mock()
        rank = AsyncMock()
        judge = AsyncMock(return_value=False)
        monkeypatch.setattr(Run.Correction, "correct", correct)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)
        monkeypatch.setattr(Decider, "decide", judge)

        outcome = self.invoke(path, "Decider", "--loop")

        assert outcome.exit_code == 0, outcome.exception
        row = results.load()[0]
        assert row["Judge"] == "No"
        assert "Judge: No" in row["Report"]
        assert row["Corrected"] == original["Corrected"]
        correct.assert_not_called()
        rank.assert_not_awaited()
        judge.assert_awaited_once()

    @pytest.mark.parametrize("force", [False, True])
    def testLoopDeciderSkipsUnchangedAcceptedPairs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: bool
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        formatter = Report()
        accepted = makeResult(Corrected="Accepted correction.", Judge="Yes")
        rejected = makeResult(
            Id=2, Corrected="Rejected correction.", Judge="No"
        )
        changed = dict(accepted, Id=3)
        changedSource = dict(accepted, Id=4)
        results.save(
            [
                dict(
                    accepted,
                    Ranker="Ranker: Correction selected 1.",
                    Report=formatter.create(accepted, []),
                ),
                dict(rejected, Report=formatter.create(rejected, [])),
                dict(
                    changed,
                    Corrected="Revised correction.",
                    Report=formatter.create(changed, []),
                ),
                dict(
                    changedSource,
                    Original="Revised source.",
                    Report=formatter.create(changedSource, []),
                ),
            ]
        )
        before = results.load()
        judge = AsyncMock(return_value=True)
        monkeypatch.setattr(Decider, "decide", judge)
        options = ["--loop", "--force"] if force else ["--loop"]

        outcome = self.invoke(path, "Decider", *options)

        assert outcome.exit_code == 0, outcome.exception
        assert "3/4 row(s)" in outcome.output
        assert [call.args[0] for call in judge.await_args_list] == [
            Comparison(
                original=rejected["Original"], correction="Rejected correction."
            ),
            Comparison(
                original=accepted["Original"], correction="Revised correction."
            ),
            Comparison(
                original="Revised source.", correction="Accepted correction."
            ),
        ]
        after = results.load()
        rank = before[0]["Ranker"]
        assert after[0] == dict(
            before[0], Report=formatter.create(accepted, [rank])
        )
        assert all(row["Judge"] == "Yes" for row in after)
        assert all(Report.separator not in row["Report"] for row in after)
        assert all("Judge: No" not in row["Report"] for row in after[1:])

        outcome = self.invoke(path, "Decider", *options)

        assert outcome.exit_code == 0, outcome.exception
        assert "No rows processed" in outcome.output
        assert judge.await_count == 3
        assert results.load() == after

    def testLoopIgnoresStaleRankerFindingFromLastCompletedReport(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        finding = "Ranker: Explainer 1. [priority 80.0%] (Q001) Focus issue?"
        report = finding
        results.save(
            [
                makeResult(
                    Explanation="Old explanation.",
                    Corrected="Saved correction.",
                    Report=report,
                )
            ]
        )
        explain = Mock(return_value="New explanation.")
        rank = AsyncMock(
            return_value=[
                "Ranker: Explainer selected 1.",
                finding,
                "Ranker: Guidance selected 0.",
                "Ranker: Correction selected 0.",
            ]
        )
        monkeypatch.setattr(Run.Explainer, "explain", explain)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)

        outcome = self.invoke(path, "Explainer", "--force")
        assert outcome.exit_code == 0, outcome.exception
        assert results.load()[0]["Report"] == report

        outcome = self.invoke(path, "Explainer", "--loop")
        assert outcome.exit_code == 0, outcome.exception
        assert "No rows processed" in outcome.output
        explain.assert_called_once()
        rank.assert_not_awaited()

        outcome = self.invoke(path, "Ranker", "--force")
        assert outcome.exit_code == 0, outcome.exception
        assert (
            rank.await_args_list[0].args[0].drafts["Explainer"]
            == "New explanation."
        )
        assert finding not in outcome.output
        row = results.load()[0]
        assert finding in Report().expandRanking(row["Ranker"])
        assert row["Report"] == report
        outcome = self.invoke(path, "Explainer", "--loop")
        assert outcome.exit_code == 0, outcome.exception
        assert "No rows processed" in outcome.output
        explain.assert_called_once()
        rank.assert_awaited_once()

    @pytest.mark.parametrize("loop", [False, True])
    def testRankerResumesWhenOnlyOneDraftWasReviewed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loop: bool
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(
                    Corrected="Saved correction.",
                    Report=(
                        "Harness: Report\n"
                        "Scope: Explainer\n"
                        "Ranker: Explainer selected 0."
                    ),
                )
            ]
        )
        rank = AsyncMock(
            return_value=[
                "Ranker: Explainer selected 0.",
                "Ranker: Guidance selected 0.",
                "Ranker: Correction selected 0.",
            ]
        )
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)

        options = ["--loop"] if loop else []
        outcome = self.invoke(path, "Ranker", *options)
        assert outcome.exit_code == 0, outcome.exception
        row = results.load()[0]
        assert rank.await_args_list[0].args[0].drafts == {
            "Explainer": row["Explanation"],
            "Guidance": row["Guidance"],
            "Correction": row["Corrected"],
        }

        assert "Ranker: Correction selected 0." not in outcome.output
        assert row["Ranker"] == (
            "Ranker: Explainer selected 0.\n"
            "        Guidance selected 0.\n"
            "        Correction selected 0."
        )
        assert row["Report"].endswith("Ranker: Explainer selected 0.")

        outcome = self.invoke(path, "Ranker", *options)
        assert outcome.exit_code == 0, outcome.exception
        assert "1/1 complete" in outcome.output
        rank.assert_awaited_once()

    def testLoopDoesNotRepeatWriterForExecutionFailureAlone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save([makeResult()])
        original = results.load()[0]
        explain = Mock(side_effect=ValueError("Writer failed"))
        rank = AsyncMock(return_value=["Ranker: Explainer selected 0."])
        monkeypatch.setattr(Run.Explainer, "explain", explain)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)

        outcome = self.invoke(path, "Explainer", "--force")
        assert outcome.exit_code == 1, outcome.output
        assert results.load()[0]["Explanation"] == original["Explanation"]
        assert Flag(path).load("Explanation") == {("Generic", 1)}
        explain.assert_called_once()
        rank.assert_not_awaited()

        outcome = self.invoke(path, "Explainer", "--loop")
        assert outcome.exit_code == 0, outcome.exception
        assert "0/1 row(s) have actionable report feedback" in outcome.output
        assert results.load()[0] == original
        assert Flag(path).load("Explanation") == {("Generic", 1)}
        explain.assert_called_once()
        rank.assert_not_awaited()

    def testLoopDoesNotReuseRejectionOfAnOlderCorrection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(
                    Corrected="Old correction.",
                    Judge="No",
                    Report=(
                        "Harness: Report\n"
                        'Correction: "Old correction."\n'
                        "Judge: No"
                    ),
                )
            ]
        )
        correct = Mock(return_value="New correction.")
        rank = AsyncMock(return_value=["Ranker: Correction selected 0."])
        judge = AsyncMock()
        monkeypatch.setattr(Run.Correction, "correct", correct)
        monkeypatch.setattr(Run.Ranker, "evaluate", rank)
        monkeypatch.setattr(Decider, "decide", judge)

        outcome = self.invoke(path, "Correction", "--force")
        assert outcome.exit_code == 0, outcome.exception
        outcome = self.invoke(path, "Ranker", "--loop", "--force")
        assert outcome.exit_code == 0, outcome.exception
        outcome = self.invoke(path, "Correction", "--loop")
        assert outcome.exit_code == 0, outcome.exception
        assert "No rows processed" in outcome.output
        assert results.load()[0]["Report"] == (
            'Harness: Report\nCorrection: "Old correction."\nJudge: No'
        )
        correct.assert_called_once()
        judge.assert_not_awaited()

    @pytest.mark.parametrize(
        ("header", "verdict"),
        [
            ("Harness: Report", "No"),
            ("Hardness: Report", "No"),
            (None, "No"),
            (None, None),
        ],
    )
    def testRestartUsesPriorReportAndKeepsBothRounds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        header: str | None,
        verdict: str | None,
    ) -> None:
        inputFile = makeDb(tmp_path / "input.db", 3)
        makeQuestionary(inputFile, [("Generic", 2, 2)])
        source = tmp_path / "previous.db"
        target = tmp_path / "next.db"
        report = (
            f"{header}\n"
            'Class: "REFERENCE_LABEL"\n'
            'Explainer: "Earlier explanation."\n'
            'Guidance: "Earlier guidance."\n'
            'Correction: "Earlier correction."\n'
            "Ranker: Explainer 1. [priority 80.0%] (Q001) Focus issue?\n"
            "Guidance (local check): Missing actions.\n"
            "Judge: No\n"
            'Failure (Decider): "BACKEND_DETAILS"'
        )

        if header is None:
            report = Report().create(
                makeResult(
                    Original="text 2",
                    Explanation="Earlier explanation.",
                    Guidance="Earlier guidance.",
                    Corrected="Earlier correction.",
                    Judge=verdict,
                ),
                ["Ranker: Explainer 1. [priority 80.0%] (Q001) Focus issue?"],
            )

        Results(source).save(
            [makeResult(Id=2, Original="text 2", Report=report)]
        )
        original = source.read_bytes()
        prompts: list[str] = []
        outputs = ["New explanation.", "New guidance.", "New correction."]
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)

        def respond(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            messages = body["messages"]
            prompt = next(
                message["content"]
                for message in messages
                if message["role"] == "user"
            )
            output = outputs[len(prompts)]
            prompts.append(prompt)

            return httpx2.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "model": Provider.defaultModel,
                    "created": 0,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": output},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        client = Client(transport=httpx2.MockTransport(respond))
        monkeypatch.setattr(Provider, "makeClient", Mock(return_value=client))
        rank = AsyncMock(return_value=[])
        decide = AsyncMock(return_value=True)
        monkeypatch.setattr(Run.Ranker, "review", rank)
        monkeypatch.setattr(Decider, "decide", decide)

        outcome = CliRunner().invoke(
            Run.app,
            [
                "--input",
                str(inputFile),
                "--restart",
                str(source.with_suffix("")),
                "--out",
                str(target),
                "--remote",
                "http://192.0.2.10/v1",
            ],
        )

        assert outcome.exit_code == 0, outcome.exception
        assert source.read_bytes() == original
        assert len(prompts) == 3

        for prompt in prompts:
            assert "Previous round for this agent" in prompt
            assert "REFERENCE_LABEL" not in prompt
            assert "BACKEND_DETAILS" not in prompt

        assert "Earlier explanation." in prompts[0]
        assert "Focus issue?" in prompts[0]
        assert "Earlier guidance." not in prompts[0]
        assert "Earlier guidance." in prompts[1]
        assert ("Missing actions." in prompts[1]) == (header is not None)
        assert "Focus issue?" not in prompts[1]
        assert "New explanation." in prompts[1]
        assert "Earlier correction." in prompts[2]
        assert ("Judge: No" in prompts[2]) == (verdict == "No")
        assert "New guidance." in prompts[2]
        rank.assert_awaited_once()
        decide.assert_awaited_once_with(
            Comparison(original="text 2", correction="New correction.")
        )
        rows = Results(target).load()
        assert [row["Id"] for row in rows] == [2]
        assert rows[0]["Fold"] == 2
        assert rows[0]["Judge"] == "Yes"
        assert rows[0]["Report"].startswith('Original: "text 2"\n')
        assert 'Correction: "New correction."' in rows[0]["Report"]
        assert "Earlier correction." not in rows[0]["Report"]

    @pytest.mark.parametrize(
        ("report", "original", "samePath", "message"),
        [
            ("Pending", "text 1", False, "has no full Harness report"),
            ("Harness: Report", "other text", False, "input does not match"),
            ("Harness: Report", "text 1", True, "already exists"),
        ],
    )
    def testRestartRejectsInvalidInputBeforeCallingModels(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        report: str,
        original: str,
        samePath: bool,
        message: str,
    ) -> None:
        inputFile = makeDb(tmp_path / "input.db", 1)
        source = tmp_path / "previous.db"
        target = source if samePath else tmp_path / "next.db"
        Results(source).save([makeResult(Original=original, Report=report)])
        process = Mock(side_effect=AssertionError("Unexpected pipeline run"))
        monkeypatch.setattr(Run.Runner, "process", process)

        result = CliRunner().invoke(
            Run.app,
            [
                "--input",
                str(inputFile),
                "--restart",
                str(source),
                "--out",
                str(target),
            ],
        )

        assert result.exit_code == 2, result.exception
        assert message in result.output
        process.assert_not_called()
        assert target.exists() is samePath

    @pytest.mark.parametrize(
        ("agent", "field"),
        [
            (Run.AgentName.Explainer, "Explanation"),
            (Run.AgentName.Guidance, "Guidance"),
            (Run.AgentName.Correction, "Corrected"),
        ],
    )
    def testRerunWriterUsesOnlyStoredInputs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: Run.AgentName,
        field: str,
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(
                    Corrected="Old correction.",
                    Fold=None,
                    Report="Decider: Stored note.",
                    Judge="Yes",
                )
            ]
        )
        original = results.load()[0]
        self.isolate(agent, monkeypatch)
        calls: list[str] = []

        def run(
            self: Agent[Any, Any], prompt: str, *, deps: Any
        ) -> SimpleNamespace:
            assert Session().get() == path
            assert "Classification: Sarcasm" in prompt
            assert original["Original"] in prompt
            assert (deps.category, deps.rowId) == ("Generic", 1)
            assert (deps.classification, deps.probability) == ("Sarcasm", 0.9)

            if agent in [Run.AgentName.Guidance, Run.AgentName.Correction]:
                assert original["Explanation"] in prompt

            if agent == Run.AgentName.Correction:
                assert original["Guidance"] in prompt

            calls.append(prompt)
            return SimpleNamespace(output="New draft.")

        monkeypatch.setattr(Agent, "run_sync", run)
        outcome = self.invoke(path, agent.value.lower(), "--force")

        assert outcome.exit_code == 0, outcome.exception
        assert len(calls) == 1
        text = "Sarcasm: New draft." if field == "Explanation" else "New draft."
        assert results.load() == [dict(original, **{field: text})]

    def testRerunRankerSavesAdviceWithoutChangingReport(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = Run.AgentName.Ranker
        path = tmp_path / "session.db"
        rank = (
            "Ranker: Review Guidance first.\n"
            "Ranker: 2. [Minor] Correction (CorrectionFraming): Old note."
        )
        decide = "Decider: Old note.\nDecider: Another old note."
        local = "Correction (local check): Old check."
        results = Results(path)
        results.save(
            [
                makeResult(
                    Corrected="Saved correction.",
                    Probability=None,
                    Report=f"{rank}\n{decide}\n{local}",
                    Judge="Yes",
                )
            ]
        )
        original = results.load()[0]
        options = Ranker().options
        self.isolate(agent, monkeypatch)
        review = AsyncMock(
            return_value=[
                Finding(
                    stage="Explainer",
                    code="Q001",
                    probability=0.12,
                    question=options["Q001"],
                ),
                Finding(
                    stage="Correction",
                    code="Q081",
                    probability=0.68,
                    question=options["Q081"],
                ),
            ]
        )
        monkeypatch.setattr(Ranker, "review", review)
        monkeypatch.setattr(
            Ranker,
            "select",
            AsyncMock(
                return_value={
                    "Explainer": 1,
                    "Guidance": 0,
                    "Correction": 0,
                }
            ),
        )

        outcome = self.invoke(path, agent.value, "--force")

        assert outcome.exit_code == 0, outcome.exception
        review.assert_awaited_once_with(
            Drafts(
                classification="Sarcasm",
                statement=original["Original"],
                drafts={
                    "Explainer": original["Explanation"],
                    "Guidance": original["Guidance"],
                    "Correction": original["Corrected"],
                },
            )
        )

        rank = (
            "Ranker: Explainer selected 1.\n"
            "        Explainer 1. [priority 12.0%] (Q001) "
            f"{options['Q001']}\n"
            "        Guidance selected 0.\n"
            "        Correction selected 0."
        )
        assert rank not in outcome.output
        assert results.load() == [dict(original, Ranker=rank)]

    @pytest.mark.parametrize("answer", [True, False])
    def testRerunDeciderUsesOnlyThePairAndFinalizesReport(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        answer: bool,
    ) -> None:
        agent = Run.AgentName.Decider
        path = tmp_path / "session.db"
        results = Results(path)
        rank = (
            "Ranker: Correction selected 1.\n"
            "        Correction 1. Saved finding."
        )
        results.save(
            [
                makeResult(
                    Corrected="Saved correction.",
                    Prediction=None,
                    Probability=None,
                    Explanation=None,
                    Guidance=None,
                    Report="Ranker: Saved advice.\nDecider: Historical note.",
                    Judge=None,
                    Ranker=rank,
                )
            ]
        )
        original = results.load()[0]
        self.isolate(agent, monkeypatch)
        decide = AsyncMock(return_value=answer)
        monkeypatch.setattr(Decider, "decide", decide)

        outcome = self.invoke(path, agent.value)

        assert outcome.exit_code == 0, outcome.exception
        decide.assert_awaited_once_with(
            Comparison(
                original=original["Original"], correction=original["Corrected"]
            )
        )
        row = results.load()[0]
        verdict = "Yes" if answer else "No"
        assert row == dict(original, Judge=verdict, Report=row["Report"])
        lines = row["Report"].splitlines()
        assert lines[0] == f'Original: "{original["Original"]}"'
        assert "Predict: Pending" in lines
        assert "Explainer: Pending" in lines
        assert "Guidance: Pending" in lines
        assert 'Correction: "Saved correction."' in lines
        assert lines[-4:-1] == [
            "Ranker: Correction selected 1.",
            "        Correction 1. Saved finding.",
            "",
        ]
        assert "Ranker: Saved advice." not in lines
        assert lines[-1] == f"Judge: {verdict}"

        outcome = self.invoke(path, agent.value)
        assert outcome.exit_code == 0, outcome.exception
        assert "No rows processed" in outcome.output
        decide.assert_awaited_once()

    @pytest.mark.parametrize("changed", [False, True])
    def testFailedStandaloneDeciderKeepsPublishedProgress(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        original = makeResult(Corrected="Saved correction.", Judge="Yes")
        original["Report"] = Report().create(original, [])
        current = dict(original, Explanation="Updated explanation.")

        if changed:
            current["Corrected"] = "Updated correction."

        results.save([current])
        decide = AsyncMock(side_effect=ValueError("Failed to decide"))
        monkeypatch.setattr(Decider, "decide", decide)

        outcome = self.invoke(path, "Decider", "--force")

        assert outcome.exit_code == 1, outcome.output
        row = results.load()[0]
        assert row["Judge"] == (None if changed else "Yes")
        assert row["Report"] == Report().create(row, [])
        assert 'Explainer: "Updated explanation."' in row["Report"]
        assert Flag(path).load("Decider") == {("Generic", 1)}

    def testStandaloneDeciderPublishesBeforeAnInterruptedRun(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        rows = [
            makeResult(Id=1, Corrected="First draft.", Explanation="Updated."),
            makeResult(Id=2, Corrected="Second draft."),
            makeResult(Id=3, Corrected="Third draft."),
        ]
        results.save(rows)
        first, second, third = results.load()
        formatter = Report()

        async def decide(pair: Comparison) -> bool:
            published = results.load()
            assert published[1]["Report"] == formatter.create(second, [])
            assert published[2]["Report"] == formatter.create(third, [])

            if pair.correction == first["Corrected"]:
                assert published[0]["Report"] == formatter.create(first, [])
                return True

            assert published[0]["Report"] == formatter.create(
                dict(first, Judge="Yes"), []
            )
            raise ConnectionFailure("Disconnected")

        judge = AsyncMock(side_effect=decide)
        monkeypatch.setattr(Decider, "decide", judge)
        outcome = self.invoke(path, "Decider", "--loop")

        assert outcome.exit_code == 1, outcome.exception
        assert "Disconnected" in outcome.output
        assert judge.await_count == 2
        saved = results.load()
        assert [row["Judge"] for row in saved] == ["Yes", None, None]
        assert all(row["Report"] == formatter.create(row, []) for row in saved)
        assert not Flag(path).load("Decider")

        with sqlite3.connect(path) as connection:
            history = connection.execute(
                "SELECT ResultId, Previous FROM History "
                "WHERE Field = 'Report' ORDER BY Id"
            ).fetchall()

        assert history == [
            (1, first["Report"]),
            (2, second["Report"]),
            (3, third["Report"]),
            (1, formatter.create(first, [])),
        ]

    @pytest.mark.parametrize(
        ("agent", "field", "value"),
        [
            ("Explainer", "Original", " "),
            ("Explainer", "Prediction", None),
            ("Guidance", "Explanation", None),
            ("Correction", "Probability", 1.1),
            ("Correction", "Guidance", " "),
            ("Ranker", "Guidance", None),
            ("Decider", "Original", None),
            ("Decider", "Corrected", "Pending"),
        ],
    )
    def testRerunRejectsIncompleteSessionBeforeCallingAnyAgent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        agent: str,
        field: str,
        value: Any,
    ) -> None:
        path = tmp_path / "session.db"
        row = makeResult(Corrected="Ready.")

        match agent:
            case "Explainer":
                row["Explanation"] = None
            case "Guidance":
                row["Guidance"] = None
            case "Correction":
                row["Corrected"] = "Pending"

        Results(path).save(
            [
                row,
                dict(row, Id=2) | {field: value},
            ]
        )
        original = path.read_bytes()
        select = Mock(side_effect=AssertionError("Agent instantiated"))
        monkeypatch.setattr(Run.Runner, "select", select)

        outcome = self.invoke(path, agent)

        assert outcome.exit_code == 2, outcome.exception
        assert "Generic Id=2" in outcome.output
        assert f"{field}." in outcome.output
        assert path.read_bytes() == original
        select.assert_not_called()

    @pytest.mark.parametrize("kind", ["missing", "input", "empty"])
    def testRerunRequiresExistingSessionWithRows(
        self, tmp_path: Path, kind: str
    ) -> None:
        path = tmp_path / "session.db"

        match kind:
            case "input":
                makeDb(path, 1)
            case "empty":
                Results(path).save([])

        outcome = self.invoke(path, "Explainer")

        assert outcome.exit_code == 2, outcome.exception

        if kind == "empty":
            assert "No result rows are stored" in outcome.output
        else:
            assert "Cannot read session" in outcome.output

        assert path.exists() == (kind != "missing")

    @pytest.mark.parametrize(
        "options",
        [
            ["--agent", "Correction"],
            ["--agent", "Guidance", "--dry-run"],
            ["--session", "unused.db"],
            ["--agent", "Explainer", "--session", "unused.db", "--dry-run"],
            ["--agent", "Correction", "--session", "unused.db", "--dry-run"],
            [
                "--agent",
                "Correction",
                "--session",
                "unused.db",
                "--input",
                "in.db",
            ],
            [
                "--agent",
                "Correction",
                "--session",
                "unused.db",
                "--out",
                "out.db",
            ],
            ["--agent", "Correction", "--session", "unused.db", "--max", "1"],
        ],
    )
    def testRerunRejectsIncompatibleOptions(self, options: list[str]) -> None:
        outcome = CliRunner().invoke(Run.app, options)

        assert outcome.exit_code == 2
        assert "Use --agent and --session together" in outcome.output

    @pytest.mark.parametrize(
        "options",
        [
            ["--force"],
            ["--agent", "Explainer", "--force"],
            ["--session", "unused.db", "--force"],
        ],
    )
    def testForceRequiresAgentAndSession(self, options: list[str]) -> None:
        outcome = CliRunner().invoke(Run.app, options)

        assert outcome.exit_code == 2
        assert "Use --force only with --agent and --session" in outcome.output

    def testRerunKeepsFailedOutputAndUpdatesOnlySelectedFlags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        results.save(
            [
                makeResult(Id=1, Corrected="Keep previous."),
                makeResult(Id=2, Corrected="Previous correction."),
            ]
        )
        flag = {
            "Category": "Generic",
            "Location": "Correction",
            "Reason": "Old",
        }
        Flag(path).save(
            [
                dict(flag, Id=1),
                dict(flag, Id=2),
                dict(flag, Id=2, Location="Ranker", Reason="Keep"),
            ]
        )
        run = Mock(
            side_effect=[
                RuntimeError("New error"),
                SimpleNamespace(output="New."),
            ]
        )
        monkeypatch.setattr(Agent, "run_sync", run)

        outcome = self.invoke(path, "Correction", "--force")

        assert outcome.exit_code == 1
        assert "Correction failed on 1 row(s)" in outcome.output
        assert [row["Corrected"] for row in results.load()] == [
            "Keep previous.",
            "New.",
        ]
        with sqlite3.connect(path) as connection:
            flags = connection.execute(
                "SELECT Id, Location, Reason FROM Flag ORDER BY Id, Location"
            ).fetchall()

        assert flags == [(1, "Correction", "New error"), (2, "Ranker", "Keep")]

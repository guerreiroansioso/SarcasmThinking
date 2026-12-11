"""Tests for the deterministic XGBoost agent."""

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from Agents.Boost import Boost, Prediction
from Errors import Errors


def makeQuestionary(path: Path, rows: list[tuple[str, int, int]]) -> Path:
    columns = ", ".join(f'"{number}" REAL NOT NULL' for number in range(1, 33))

    with sqlite3.connect(path) as connection:
        connection.execute(
            f"CREATE TABLE Questionary ("
            "Category TEXT NOT NULL, "
            "Id INTEGER NOT NULL, "
            f"Fold INTEGER NOT NULL, {columns}, "
            "PRIMARY KEY (Category, Id))"
        )

        for category, rowId, fold in rows:
            features = ", ".join(str(float(number)) for number in range(1, 33))
            connection.execute(
                f"INSERT INTO Questionary VALUES (?, ?, ?, {features})",
                (category, rowId, fold),
            )

    return path


class BoostCases:
    def testPredictionValidatesBounds(self) -> None:
        Prediction(label="Sarcasm", probability=0.5, fold=3)

        with pytest.raises(ValidationError):
            Prediction(label="Sarcasm", probability=1.5, fold=3)

        with pytest.raises(ValidationError):
            Prediction(label="Sarcasm", probability=-0.1, fold=3)

        tooLow: int = 0
        tooHigh: int = 6

        with pytest.raises(ValidationError):
            Prediction(label="Sarcasm", probability=0.5, fold=tooLow)

        with pytest.raises(ValidationError):
            Prediction(label="Sarcasm", probability=0.5, fold=tooHigh)

    def testFindReturnsFoldAndFeatures(self, tmp_path: Path) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Generic", 1, 3)])

        fold, values = Boost(path).find("Generic", 1)

        assert fold == 3
        assert values == [float(number) for number in range(1, 33)]

    def testFindUnknownCategoryFails(self, tmp_path: Path) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Generic", 1, 3)])

        with pytest.raises(ValueError) as caught:
            Boost(path).find("Nowhere", 1)

        assert "BO001" in str(caught.value)

    def testFindMissingRowFails(self, tmp_path: Path) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Generic", 1, 3)])

        with pytest.raises(ValueError) as caught:
            Boost(path).find("Generic", 99)

        assert "BO001" in str(caught.value)

    def testPredictReturnsPrediction(self, tmp_path: Path) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Generic", 1, 1)])

        prediction = Boost(path).predict("Generic", 1)

        assert prediction.label in ("Sarcasm", "Not sarcasm")
        assert 0.0 <= prediction.probability <= 1.0
        assert prediction.fold == 1

    def testPredictMissingArtifactFails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Generic", 1, 1)])
        monkeypatch.setattr(Boost, "artifacts", tmp_path / "no-artifacts")
        boost = Boost(path)

        with pytest.raises(ValueError) as caught:
            boost.predict("Generic", 1)

        assert "BO002" in str(caught.value)

    def testReadRejectsNonDictJson(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bad = tmp_path / "boost.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        monkeypatch.setattr(Boost, "boostFile", bad)

        with pytest.raises(ValueError) as caught:
            Boost.read(Boost.__new__(Boost))

        assert "BO004" in str(caught.value)

    def testFeatureNamesRequiresThirtyTwo(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"features": ["f"] * 31}

        with pytest.raises(ValueError) as caught:
            boost.featureNames()

        assert "BO004" in str(caught.value)

    def testFeatureNamesRequiresStrings(self) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"features": ["f"] * 31 + [7]}

        with pytest.raises(ValueError) as caught:
            boost.featureNames()

        assert "BO004" in str(caught.value)

    def testFeatureNamesRequiresList(self) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"features": "nope"}

        with pytest.raises(ValueError) as caught:
            boost.featureNames()

        assert "BO004" in str(caught.value)

    def testThresholdRejectsOutOfRange(self) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"threshold": 1.5}

        with pytest.raises(ValueError) as caught:
            boost.thresholdAt()

        assert "BO004" in str(caught.value)

    def testThresholdRejectsNonNumber(self) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"threshold": "high"}

        with pytest.raises(ValueError) as caught:
            boost.thresholdAt()

        assert "BO004" in str(caught.value)

    def testThresholdAcceptsBoundaryValues(self) -> None:
        boost = Boost.__new__(Boost)

        boost.boost = {"threshold": 0.0}

        assert boost.thresholdAt() == 0.0

        boost.boost = {"threshold": 1.0}

        assert boost.thresholdAt() == 1.0

    def testPositiveMustBeSarc(self) -> None:
        boost = Boost.__new__(Boost)
        boost.boost = {"positive": "notsarc"}

        with pytest.raises(ValueError) as caught:
            boost.positiveAt()

        assert "BO004" in str(caught.value)

    def testReadLoadsRealConfig(self) -> None:
        boost = Boost(Path("Input/Sarcasm.db"))

        assert len(boost.features) == 32
        assert 0.0 <= boost.threshold <= 1.0
        assert boost.positive == "sarc"

    def testTagsMapping(self) -> None:
        assert Boost.tags == {
            "sarc": "Sarcasm",
            "notsarc": "Not sarcasm",
        }

    def testRealArtifactsProduceFiniteProbability(self, tmp_path: Path) -> None:
        path = makeQuestionary(tmp_path / "input.db", [("Rhetorical", 4, 2)])

        prediction = Boost(path).predict("Rhetorical", 4)

        assert prediction.fold == 2
        assert 0.0 <= prediction.probability <= 1.0

    def testErrorsRegistryMentionsBoostCodes(self) -> None:
        for code in ["BO001", "BO002", "BO003", "BO004"]:
            assert code in Errors.codes

    def testBoostFileIsValidJson(self) -> None:
        with Boost.boostFile.open(encoding="utf-8") as handle:
            boost = json.load(handle)

        assert isinstance(boost, dict)

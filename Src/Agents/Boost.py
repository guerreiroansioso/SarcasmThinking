"""Deterministic XGBoost agent for precomputed feature rows."""

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import xgboost as xgb
from pydantic import BaseModel, Field

from Database.Input import Input
from Errors import Errors


class Prediction(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)
    fold: int = Field(ge=1, le=5)


class Boost:
    columns: ClassVar[list[str]] = [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "10",
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "17",
        "18",
        "19",
        "20",
        "21",
        "22",
        "23",
        "24",
        "25",
        "26",
        "27",
        "28",
        "29",
        "30",
        "31",
        "32",
    ]
    artifacts: ClassVar[Path] = (
        Path(__file__).resolve().parents[2] / "Artifacts"
    )
    boostFile: ClassVar[Path] = artifacts / "Boost.json"
    tags: ClassVar[dict[str, str]] = {
        "sarc": "Sarcasm",
        "notsarc": "Not sarcasm",
    }
    query: ClassVar[dict[str, str]] = {
        "Row": (
            "SELECT Fold, "
            + ", ".join(f'"{column}"' for column in columns)
            + " FROM Questionary WHERE Category = ? AND Id = ?"
        ),
    }

    def __init__(self, inputFile: str | Path) -> None:
        self.inputFile = Path(inputFile)
        self.boost = self.read()
        self.features = self.featureNames()
        self.threshold = self.thresholdAt()
        self.positive = self.positiveAt()

    def read(self) -> dict[str, Any]:
        with self.boostFile.open(encoding="utf-8") as handle:
            boost = json.load(handle)

        if not isinstance(boost, dict):
            Errors().fail("BO004")

        return boost

    def featureNames(self) -> list[str]:
        rawFeatures = self.boost.get("features")

        if not isinstance(rawFeatures, list) or len(rawFeatures) != 32:
            Errors().fail("BO004")

        features = []

        for feature in rawFeatures:
            if not isinstance(feature, str):
                Errors().fail("BO004")

            features.append(feature)

        return features

    def thresholdAt(self) -> float:
        rawThreshold = self.boost.get("threshold")

        if not isinstance(rawThreshold, int | float):
            Errors().fail("BO004")

        threshold = float(rawThreshold)

        if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            Errors().fail("BO004")

        return threshold

    def positiveAt(self) -> str:
        positive = self.boost.get("positive")

        if positive != "sarc":
            Errors().fail("BO004")

        return str(positive)

    def find(self, category: str, rowId: int) -> tuple[int, list[float]]:
        if category not in Input.tables:
            Errors().fail("BO001")

        with sqlite3.connect(self.inputFile) as connection:
            row = connection.execute(
                self.query["Row"],
                (category, rowId),
            ).fetchone()

        if row is None:
            Errors().fail("BO001")

        values = []

        for value in row[1:]:
            values.append(float(value))

        return int(row[0]), values

    def predict(self, category: str, rowId: int) -> Prediction:
        fold, values = self.find(category, rowId)

        artifact = self.artifacts / f"Fold{fold:02}.ubj"

        if not artifact.is_file():
            Errors().fail("BO002")

        booster = xgb.Booster()
        booster.load_model(artifact)
        matrix = xgb.DMatrix(
            np.array([values], dtype=np.float32),
            feature_names=self.features,
        )
        probability = float(booster.predict(matrix)[0])

        if (
            not math.isfinite(probability)
            or probability < 0.0
            or probability > 1.0
        ):
            Errors().fail("BO003")

        internal = self.positive if probability >= self.threshold else "notsarc"
        label = self.tags[internal]

        return Prediction(label=label, probability=probability, fold=fold)

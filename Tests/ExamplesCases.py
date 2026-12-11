"""Synthetic composition is independent of the input database."""

import builtins
import sqlite3
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from Tools.Coach import Pattern
from Tools.Examples import Examples


class ExamplesCases:
    @pytest.mark.parametrize(
        "pattern", ["Contrast", "Hyperbole", "Question", "Literal", "Mixed"]
    )
    @pytest.mark.parametrize("variant", [0, 1, 5, 11])
    def testComposesSeveralCoherentInputs(
        self, pattern: Pattern, variant: int
    ) -> None:
        composer = Examples()
        examples = composer.compose(pattern, variant)

        assert examples == composer.compose(pattern, variant)
        assert len(examples) == 3
        statements: set[str] = set()

        for example in examples:
            statements.add(example.statement)
            assert example.origin == "AuthoredSynthetic"
            assert len(example.sources) == 3
            assert example.sources[0].kind == "SyntheticSituation"
            assert example.sources[1].kind == "SyntheticTechnique"
            assert example.sources[2].kind == "SyntheticResponseStyle"
            assert example.sources[0].id in [
                "Locker",
                "Garden",
                "Museum",
                "Ferry",
                "Bakery",
                "Observatory",
            ]
            assert "{" not in example.statement
            assert "{" not in example.explanation
            assert "{" not in example.guidance

            if pattern != "Mixed":
                assert example.pattern == pattern

            assert 20 <= len(example.explanation.split()) <= 40
            paragraph, actions = example.guidance.split("\n\n")
            assert 30 <= len(paragraph.split()) <= 55
            assert len(actions.splitlines()) == 2

        assert len(statements) == 3

    def testVariationChangesSyntheticInputs(self) -> None:
        assert Examples().compose("Question", 0) != Examples().compose(
            "Question", 1
        )

    def testNoDatabaseOrFileAccess(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def deny(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("Synthetic composition must not access files/databases")

        monkeypatch.setattr(sqlite3, "connect", deny)
        monkeypatch.setattr(builtins, "open", deny)
        monkeypatch.setattr(Path, "read_text", deny)
        monkeypatch.setattr(Path, "read_bytes", deny)

        assert len(Examples().compose("Mixed", 3)) == 3

    def testDoesNotAcceptDatabaseText(self) -> None:
        with pytest.raises(ValidationError):
            Examples().compose("Input database text")  # type: ignore[arg-type]

    def testNegativeVariantRejected(self) -> None:
        with pytest.raises(ValidationError):
            Examples().compose("Mixed", -1)

    def testEverySyntheticCombinationFitsItsDemonstratedContract(self) -> None:
        composer = Examples()
        combinations = product(
            composer.scenarios, composer.techniques, composer.styles
        )

        for scenario, technique, style in combinations:
            example = composer.write(scenario, technique, style)
            paragraph, actions = example.guidance.split("\n\n")
            assert 20 <= len(example.explanation.split()) <= 40
            assert 30 <= len(paragraph.split()) <= 55

            for action in actions.splitlines():
                assert 2 <= len(action.partition(". ")[2].split()) <= 6

    def testResponseStyleActuallyChangesTheComposedExample(self) -> None:
        composer = Examples()
        scenario = composer.scenarios[0]
        technique = composer.techniques[0]
        explanations: set[str] = set()
        guidance: set[str] = set()

        for style in composer.styles:
            example = composer.write(scenario, technique, style)
            explanations.add(example.explanation)
            guidance.add(example.guidance)

        assert len(explanations) == 3
        assert len(guidance) == 3

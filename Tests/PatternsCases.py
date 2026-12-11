"""Tests for the regex rule catalog in Src/Tools/Patterns.py."""

import pytest

from Tools.Patterns import Patterns, Rule


class PatternsCases:
    def testCatalogHasAtLeastFiveHundredRules(self) -> None:
        assert len(Patterns().rules) >= 500

    def testEverySampleFullmatchesItsExpression(self) -> None:
        for rule in Patterns().rules.values():
            assert Patterns().pattern(rule.name).fullmatch(rule.sample)

    def testNamesAreUnique(self) -> None:
        rules = Patterns().names()
        assert len(rules) == len(set(rules))

    def testExpressionsAreUnique(self) -> None:
        expressions = [rule.expression for rule in Patterns().rules.values()]
        assert len(expressions) == len(set(expressions))

    def testCountMatchesCatalog(self) -> None:
        assert Patterns().count() == len(Patterns().rules)

    def testCategoriesArePopulated(self) -> None:
        patterns = Patterns()

        for category in patterns.categories():
            assert patterns.inCategory(category)

    def testCheckRequiresFullMatch(self) -> None:
        assert Patterns().check("Integer", "12345")
        assert not Patterns().check("Integer", "12a45")

    def testSearchFindsRuleAnywhere(self) -> None:
        assert Patterns().search("Integer", "abc123def")
        assert not Patterns().search("Integer", "abcdef")

    def testFindReturnsEveryMatch(self) -> None:
        assert Patterns().find("Integer", "a1b22c333") == ["1", "22", "333"]

    def testRuleReturnsRuleModel(self) -> None:
        rule = Patterns().rule("Integer")

        assert isinstance(rule, Rule)
        assert rule.category == "Numbers"
        assert rule.sample == "12345"

    def testUnknownRuleFails(self) -> None:
        with pytest.raises(ValueError) as caught:
            Patterns().check("NoSuchRule", "text")

        assert "PT001" in str(caught.value)

    def testUnknownCategoryFails(self) -> None:
        with pytest.raises(ValueError) as caught:
            Patterns().inCategory("NoSuchCategory")

        assert "PT001" in str(caught.value)

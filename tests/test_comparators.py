"""Tests for field, fuzzy, and amount comparators."""

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from src.agents.comparison_agent import ComparisonAgent
from src.comparators.amount_comparator import AmountComparator
from src.comparators.field_comparator import FieldComparator
from src.comparators.fuzzy_comparator import FuzzyComparator, NameMatchStrategy
from src.models.document import (
    DocumentType,
    ExtractedField,
    ExtractionResult,
    ExtractionStatus,
)
from src.models.loan_record import CorrectionType, LoanCorrectionRecord
from src.models.review_result import MismatchSeverity


class TestFieldComparator:
    def setup_method(self):
        self.comparator = FieldComparator()

    def test_exact_match_field_matches(self):
        result = self.comparator.compare("loan_number", "12345", "12345")
        assert result.is_match is True
        assert result.similarity_score == 1.0
        assert result.mismatch_severity is None

    def test_exact_match_field_case_insensitive(self):
        result = self.comparator.compare("loan_number", "ABC123", "abc123")
        assert result.is_match is True

    def test_exact_match_field_mismatch_is_critical(self):
        result = self.comparator.compare("loan_number", "12345", "67890")
        assert result.is_match is False
        assert result.similarity_score == 0.0
        assert result.mismatch_severity == MismatchSeverity.CRITICAL

    def test_tolerant_field_close_match(self):
        result = self.comparator.compare("borrower_name", "John Smith", "john smith")
        assert result.is_match is True
        assert result.similarity_score >= 0.85

    def test_tolerant_field_mismatch_is_warning(self):
        result = self.comparator.compare("borrower_name", "John Smith", "Jane Doe")
        assert result.is_match is False
        assert result.mismatch_severity == MismatchSeverity.WARNING

    def test_critical_field_mismatch_severity(self):
        result = self.comparator.compare("interest_rate", "3.5", "4.0")
        assert result.is_match is False
        assert result.mismatch_severity == MismatchSeverity.CRITICAL

    def test_generic_field_exact_match(self):
        result = self.comparator.compare("occupancy_status", "primary", "primary")
        assert result.is_match is True
        assert result.similarity_score == 1.0

    def test_normalize_strips_whitespace(self):
        result = self.comparator.compare("loan_number", "  12345  ", "12345")
        assert result.is_match is True

    def test_fuzzy_similarity_identical(self):
        score = FieldComparator._fuzzy_similarity("hello world", "hello world")
        assert score == 1.0

    def test_fuzzy_similarity_empty_strings(self):
        assert FieldComparator._fuzzy_similarity("", "") == 1.0

    def test_fuzzy_similarity_one_empty(self):
        assert FieldComparator._fuzzy_similarity("hello", "") == 0.0


class TestFuzzyComparator:
    def setup_method(self):
        self.comparator = FuzzyComparator()

    def test_name_exact_match(self):
        score = self.comparator.compare_names("John Smith", "John Smith")
        assert score == 1.0

    def test_name_case_insensitive(self):
        score = self.comparator.compare_names("JOHN SMITH", "john smith")
        assert score == 1.0

    def test_name_strips_prefixes(self):
        score = self.comparator.compare_names("Mr. John Smith", "John Smith")
        assert score == 1.0

    def test_name_reordered_tokens(self):
        score = self.comparator.compare_names("Smith John", "John Smith")
        assert score == 1.0

    def test_name_completely_different(self):
        score = self.comparator.compare_names("John Smith", "Jane Doe")
        assert score < 0.5

    def test_name_empty_both(self):
        assert self.comparator.compare_names("", "") == 1.0

    def test_name_one_empty(self):
        assert self.comparator.compare_names("John", "") == 0.0

    def test_address_exact_match(self):
        score = self.comparator.compare_addresses(
            "123 Main Street", "123 Main Street"
        )
        assert score == 1.0

    def test_address_abbreviation_normalization(self):
        score = self.comparator.compare_addresses(
            "123 Main Street", "123 Main St"
        )
        assert score == 1.0

    def test_address_case_insensitive(self):
        score = self.comparator.compare_addresses(
            "123 MAIN ST", "123 main st"
        )
        assert score == 1.0

    def test_address_direction_abbreviations(self):
        score = self.comparator.compare_addresses(
            "456 North Oak Avenue", "456 N Oak Ave"
        )
        assert score == 1.0

    def test_address_completely_different(self):
        score = self.comparator.compare_addresses(
            "123 Main St", "789 Elm Blvd"
        )
        assert score < 0.5


class TestAmountComparator:
    def setup_method(self):
        self.comparator = AmountComparator(tolerance=0.01)

    def test_amounts_exact_match(self):
        is_match, score = self.comparator.compare_amounts("250000.00", "250000.00")
        assert is_match is True
        assert score == 1.0

    def test_amounts_within_tolerance(self):
        is_match, score = self.comparator.compare_amounts("250000.00", "250000.005")
        assert is_match is True
        assert score == 1.0

    def test_amounts_outside_tolerance(self):
        is_match, score = self.comparator.compare_amounts("250000.00", "250100.00")
        assert is_match is False
        assert score < 1.0

    def test_amounts_with_currency_symbols(self):
        is_match, score = self.comparator.compare_amounts("$250,000.00", "250000.00")
        assert is_match is True

    def test_amounts_both_zero(self):
        is_match, score = self.comparator.compare_amounts("0", "0")
        assert is_match is True
        assert score == 1.0

    def test_amounts_unparseable(self):
        is_match, score = self.comparator.compare_amounts("N/A", "250000")
        assert is_match is False
        assert score == 0.0

    def test_amounts_empty_string(self):
        is_match, score = self.comparator.compare_amounts("", "250000")
        assert is_match is False
        assert score == 0.0

    def test_rates_exact_match(self):
        is_match, score = self.comparator.compare_rates("3.500%", "3.500")
        assert is_match is True
        assert score == 1.0

    def test_rates_mismatch(self):
        is_match, score = self.comparator.compare_rates("3.500", "4.000")
        assert is_match is False
        assert score < 1.0

    def test_rates_within_precision(self):
        is_match, score = self.comparator.compare_rates("3.5000", "3.5005")
        assert is_match is True

    def test_rates_unparseable(self):
        is_match, score = self.comparator.compare_rates("abc", "3.5")
        assert is_match is False
        assert score == 0.0


class TestLevenshteinStrategy:
    def setup_method(self):
        self.comparator = FuzzyComparator(name_strategy=NameMatchStrategy.LEVENSHTEIN)

    def test_exact_match(self):
        assert self.comparator.compare_names("John Smith", "John Smith") == 1.0

    def test_case_and_prefix_insensitive(self):
        score = self.comparator.compare_names("Dr. JOHN SMITH Jr.", "john smith")
        assert score == 1.0

    def test_empty_strings(self):
        assert self.comparator.compare_names("", "") == 1.0
        assert self.comparator.compare_names("John Smith", "") == 0.0
        assert self.comparator.compare_names("", "John Smith") == 0.0

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ("kitten", "sitting", 3),
            ("", "abc", 3),
            ("abc", "", 3),
            ("same", "same", 0),
            ("jon smith", "john smith", 1),
        ],
    )
    def test_levenshtein_distance(self, a: str, b: str, expected: int):
        assert FuzzyComparator._levenshtein_distance(a, b) == expected

    def test_per_call_strategy_override(self):
        jaccard_comp = FuzzyComparator(name_strategy="jaccard")
        # Single-char typo scores 1/3 under Jaccard, 0.90 under Levenshtein
        assert jaccard_comp.compare_names("Jon Smith", "John Smith") < 0.5
        assert (
            jaccard_comp.compare_names(
                "Jon Smith", "John Smith", strategy="levenshtein"
            )
            == pytest.approx(0.9)
        )

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="Unsupported name matching strategy"):
            FuzzyComparator(name_strategy="soundex")

        with pytest.raises(ValueError, match="Unsupported name matching strategy"):
            self.comparator.compare_names("John", "Jon", strategy="invalid")


class TestComparisonRulesConfig:
    def test_default_config_loads_jaccard(self):
        comparator = FuzzyComparator.from_config()
        assert comparator.name_strategy == NameMatchStrategy.JACCARD

    def test_from_config_loads_levenshtein(self, tmp_path: Path):
        rules_file = tmp_path / "comparison_rules.yaml"
        rules_file.write_text(
            yaml.safe_dump(
                {
                    "field_rules": {
                        "fuzzy_match": {
                            "name_fields": {
                                "strategy": "levenshtein",
                                "threshold": 0.85,
                                "fields": ["borrower_name"],
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        comparator = FuzzyComparator.from_config(rules_file)
        assert comparator.name_strategy == NameMatchStrategy.LEVENSHTEIN

    def test_from_config_defaults_when_strategy_omitted(self, tmp_path: Path):
        rules_file = tmp_path / "comparison_rules.yaml"
        rules_file.write_text(
            yaml.safe_dump({"field_rules": {"fuzzy_match": {"name_fields": {"threshold": 0.85}}}}),
            encoding="utf-8",
        )
        comparator = FuzzyComparator.from_config(rules_file)
        assert comparator.name_strategy == NameMatchStrategy.JACCARD

    def test_from_config_rejects_invalid_strategy(self, tmp_path: Path):
        rules_file = tmp_path / "comparison_rules.yaml"
        rules_file.write_text(
            yaml.safe_dump(
                {"field_rules": {"fuzzy_match": {"name_fields": {"strategy": "unknown"}}}}
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported name matching strategy"):
            FuzzyComparator.from_config(rules_file)

    def test_comparison_agent_uses_configured_strategy(self, tmp_path: Path):
        def _make_config(strategy: str) -> Path:
            cfg = tmp_path / f"rules_{strategy}.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "field_rules": {
                            "fuzzy_match": {
                                "name_fields": {
                                    "strategy": strategy,
                                    "threshold": 0.85,
                                    "fields": ["borrower_name"],
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            return cfg

        def _compare_name(strategy: str, doc_name: str, record_name: str):
            agent = ComparisonAgent(config_path=_make_config(strategy))
            extraction = ExtractionResult(
                document_id="doc-1",
                document_type=DocumentType.LOAN_MODIFICATION,
                status=ExtractionStatus.COMPLETED,
                fields=[
                    ExtractedField(
                        field_name="borrower_name",
                        field_value=doc_name,
                        confidence=0.98,
                    )
                ],
            )
            record = LoanCorrectionRecord(
                correction_id="corr-1",
                loan_number="LN-100",
                correction_type=CorrectionType.LOAN_AMOUNT,
                current_value="100000",
                proposed_value="100000",
                submitted_by="analyst",
                submitted_at=datetime(2026, 3, 1),
                borrower_name=record_name,
            )
            return agent.compare(extraction, record)[0]

        # Typo: Levenshtein matches, Jaccard flags WARNING mismatch
        lev_typo = _compare_name("levenshtein", "Jon Smith", "John Smith")
        jac_typo = _compare_name("jaccard", "Jon Smith", "John Smith")
        assert lev_typo.is_match is True
        assert jac_typo.is_match is False
        assert jac_typo.mismatch_severity == MismatchSeverity.WARNING

        # Reordering: Jaccard matches, Levenshtein flags WARNING mismatch
        jac_reorder = _compare_name("jaccard", "Smith, John", "John Smith")
        lev_reorder = _compare_name("levenshtein", "Smith, John", "John Smith")
        assert jac_reorder.is_match is True
        assert lev_reorder.is_match is False
        assert lev_reorder.mismatch_severity == MismatchSeverity.WARNING

    def test_comparison_agent_respects_exact_match_critical_rate_and_empty_lists(
        self, tmp_path: Path
    ):
        rules_file = tmp_path / "custom_rules.yaml"
        rules_file.write_text(
            yaml.safe_dump(
                {
                    "field_rules": {
                        "exact_match": ["borrower_name"],
                        "fuzzy_match": {
                            "name_fields": {"strategy": "levenshtein", "fields": []},
                            "address_fields": {"fields": []},
                        },
                        "amount_fields": {"tolerance": 0.01, "fields": []},
                        "rate_fields": {"tolerance": 0.05, "fields": ["interest_rate"]},
                    },
                    "critical_fields": ["occupancy_status"],
                }
            ),
            encoding="utf-8",
        )
        agent = ComparisonAgent(config_path=rules_file)

        # Empty lists stay empty rather than restoring defaults
        assert agent.name_fields == set()
        assert agent.address_fields == set()
        assert agent.amount_fields == set()

        # borrower_name moved to exact_match rejects near match
        borrower_cmp = agent._compare_field("borrower_name", "Jon Smith", "John Smith")
        assert borrower_cmp.is_match is False
        assert borrower_cmp.similarity_score == 0.0

        # rate_fields.tolerance = 0.05 accepts a 0.04 difference and exact boundary 3.35 vs 3.30
        rate_cmp = agent._compare_field("interest_rate", "3.54", "3.50")
        assert rate_cmp.is_match is True
        boundary_rate_cmp = agent._compare_field("interest_rate", "3.35%", "3.30%")
        assert boundary_rate_cmp.is_match is True

        # critical_fields controls severity for generic and exact fields
        occ_cmp = agent._compare_field("occupancy_status", "primary", "investment")
        assert occ_cmp.is_match is False
        assert occ_cmp.mismatch_severity == MismatchSeverity.CRITICAL

        loan_cmp = agent._compare_field("loan_number", "12345", "67890")
        assert loan_cmp.is_match is False
        assert loan_cmp.mismatch_severity == MismatchSeverity.WARNING


class TestNameStrategyAccuracyComparison:
    """Compare accuracy of Jaccard vs Levenshtein across name variation categories."""

    THRESHOLD = 0.85

    TYPO_PAIRS = [
        ("Jon Smith", "John Smith"),
        ("Micheal Johnson", "Michael Johnson"),
        ("Katherine Williams", "Catherine Williams"),
        ("Robert Andersn", "Robert Anderson"),
        ("Elizabth Taylor", "Elizabeth Taylor"),
    ]

    ABBREVIATION_PAIRS = [
        ("J. Smith", "John Smith"),
        ("Wm. Johnson", "William Johnson"),
        ("Robt. Anderson", "Robert Anderson"),
        ("Chas. Williams", "Charles Williams"),
        ("John A. Smith", "John Smith"),
    ]

    REORDERING_PAIRS = [
        ("Smith, John", "John Smith"),
        ("Johnson, Michael", "Michael Johnson"),
        ("Williams, Catherine Marie", "Catherine Marie Williams"),
        ("Anderson, Robert", "Robert Anderson"),
    ]

    NON_MATCHING_PAIRS = [
        ("John Smith", "Jane Doe"),
        ("Alice Brown", "Bob White"),
        ("Michael Johnson", "David Wilson"),
        ("Robert Anderson", "Sarah Martinez"),
    ]

    def setup_method(self):
        self.jaccard = FuzzyComparator(name_strategy=NameMatchStrategy.JACCARD)
        self.levenshtein = FuzzyComparator(name_strategy=NameMatchStrategy.LEVENSHTEIN)

    @staticmethod
    def _accuracy(
        comparator: FuzzyComparator,
        pairs: list[tuple[str, str]],
        expected_match: bool,
        threshold: float,
    ) -> float:
        correct = sum(
            (comparator.compare_names(a, b) >= threshold) == expected_match
            for a, b in pairs
        )
        return correct / len(pairs)

    def test_typos_levenshtein_outperforms_jaccard(self):
        lev_acc = self._accuracy(self.levenshtein, self.TYPO_PAIRS, True, self.THRESHOLD)
        jac_acc = self._accuracy(self.jaccard, self.TYPO_PAIRS, True, self.THRESHOLD)

        assert lev_acc == 1.0
        assert jac_acc == 0.0
        assert lev_acc > jac_acc

        for a, b in self.TYPO_PAIRS:
            assert self.levenshtein.compare_names(a, b) > self.jaccard.compare_names(a, b)

    def test_abbreviations_levenshtein_scores_higher_than_jaccard(self):
        for a, b in self.ABBREVIATION_PAIRS:
            lev_score = self.levenshtein.compare_names(a, b)
            jac_score = self.jaccard.compare_names(a, b)
            assert lev_score > jac_score

        # At standard 0.85 threshold, Levenshtein catches close abbreviations (e.g. Robt.)
        lev_acc_strict = self._accuracy(
            self.levenshtein, self.ABBREVIATION_PAIRS, True, self.THRESHOLD
        )
        jac_acc_strict = self._accuracy(
            self.jaccard, self.ABBREVIATION_PAIRS, True, self.THRESHOLD
        )
        assert lev_acc_strict > jac_acc_strict

        # At a relaxed 0.65 threshold, Levenshtein matches all abbreviated pairs
        lev_acc_relaxed = self._accuracy(
            self.levenshtein, self.ABBREVIATION_PAIRS, True, 0.65
        )
        jac_acc_relaxed = self._accuracy(
            self.jaccard, self.ABBREVIATION_PAIRS, True, 0.65
        )
        assert lev_acc_relaxed == 1.0
        assert lev_acc_relaxed > jac_acc_relaxed

    def test_reordering_jaccard_outperforms_levenshtein(self):
        jac_acc = self._accuracy(
            self.jaccard, self.REORDERING_PAIRS, True, self.THRESHOLD
        )
        lev_acc = self._accuracy(
            self.levenshtein, self.REORDERING_PAIRS, True, self.THRESHOLD
        )

        assert jac_acc == 1.0
        assert lev_acc == 0.0
        assert jac_acc > lev_acc

        for a, b in self.REORDERING_PAIRS:
            assert self.jaccard.compare_names(a, b) > self.levenshtein.compare_names(a, b)

    def test_non_matching_names_both_avoid_false_positives(self):
        jac_acc = self._accuracy(
            self.jaccard, self.NON_MATCHING_PAIRS, False, self.THRESHOLD
        )
        lev_acc = self._accuracy(
            self.levenshtein, self.NON_MATCHING_PAIRS, False, self.THRESHOLD
        )

        assert jac_acc == 1.0
        assert lev_acc == 1.0

    def test_overall_accuracy_across_combined_sample_dataset(self):
        labeled_pairs = (
            [(pair, True) for pair in self.TYPO_PAIRS]
            + [(pair, True) for pair in self.ABBREVIATION_PAIRS]
            + [(pair, True) for pair in self.REORDERING_PAIRS]
            + [(pair, False) for pair in self.NON_MATCHING_PAIRS]
        )

        jac_correct = sum(
            (self.jaccard.compare_names(a, b) >= self.THRESHOLD) == expected
            for (a, b), expected in labeled_pairs
        )
        lev_correct = sum(
            (self.levenshtein.compare_names(a, b) >= self.THRESHOLD) == expected
            for (a, b), expected in labeled_pairs
        )

        jac_accuracy = jac_correct / len(labeled_pairs)
        lev_accuracy = lev_correct / len(labeled_pairs)

        # 4 reordered + 4 true negatives = 8/18 for Jaccard
        assert jac_accuracy == pytest.approx(8 / 18)
        # 5 typos + 1 abbreviation (Robt.) + 4 true negatives = 10/18 for Levenshtein
        assert lev_accuracy == pytest.approx(10 / 18)
        assert lev_accuracy > jac_accuracy

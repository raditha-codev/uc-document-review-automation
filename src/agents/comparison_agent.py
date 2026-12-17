"""Comparison Agent — validates extracted document data against loan correction records."""

import logging
from pathlib import Path
from typing import Optional

import yaml

from src.comparators.amount_comparator import AmountComparator
from src.comparators.field_comparator import (
    CRITICAL_FIELDS,
    EXACT_MATCH_FIELDS,
    FieldComparator,
)
from src.comparators.fuzzy_comparator import (
    DEFAULT_RULES_PATH,
    FuzzyComparator,
    NameMatchStrategy,
)
from src.models.document import ExtractionResult
from src.models.loan_record import LoanCorrectionRecord
from src.models.review_result import FieldComparison, MismatchSeverity

logger = logging.getLogger(__name__)

# Default fields that use specialized comparators
NAME_FIELDS = {"borrower_name", "original_borrower", "new_borrower", "recipient_name"}
ADDRESS_FIELDS = {"property_address", "recipient_address"}
AMOUNT_FIELDS = {"loan_amount", "original_amount", "current_balance", "new_payment_amount"}
RATE_FIELDS = {"interest_rate", "new_interest_rate", "coverage_percentage"}


class ComparisonAgent:
    """Compares extracted document fields against loan correction records."""

    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        rules = self._load_rules(config_path)
        field_rules = rules.get("field_rules") or {}
        fuzzy_rules = field_rules.get("fuzzy_match") or {}
        name_cfg = fuzzy_rules.get("name_fields") or {}
        address_cfg = fuzzy_rules.get("address_fields") or {}
        amount_cfg = field_rules.get("amount_fields") or {}
        rate_cfg = field_rules.get("rate_fields") or {}

        self.exact_match_fields = self._resolve_field_set(
            field_rules, "exact_match", EXACT_MATCH_FIELDS
        )
        self.name_fields = self._resolve_field_set(name_cfg, "fields", NAME_FIELDS)
        self.name_threshold = float(name_cfg.get("threshold", 0.85))
        self.address_fields = self._resolve_field_set(
            address_cfg, "fields", ADDRESS_FIELDS
        )
        self.address_threshold = float(address_cfg.get("threshold", 0.80))
        self.amount_fields = self._resolve_field_set(
            amount_cfg, "fields", AMOUNT_FIELDS
        )
        self.rate_fields = self._resolve_field_set(rate_cfg, "fields", RATE_FIELDS)
        self.critical_fields = self._resolve_field_set(
            rules, "critical_fields", CRITICAL_FIELDS
        )

        name_strategy = name_cfg.get("strategy", NameMatchStrategy.JACCARD.value)
        amount_tolerance = float(amount_cfg.get("tolerance", 0.01))
        rate_tolerance = float(rate_cfg.get("tolerance", 0.001))

        self.field_comparator = FieldComparator(
            exact_match_fields=self.exact_match_fields,
            tolerant_fields=self.name_fields | self.address_fields,
            critical_fields=self.critical_fields,
        )
        self.fuzzy_comparator = FuzzyComparator(name_strategy=name_strategy)
        self.amount_comparator = AmountComparator(
            tolerance=amount_tolerance,
            rate_tolerance=rate_tolerance,
        )

    @staticmethod
    def _resolve_field_set(
        config: dict,
        key: str,
        default: set[str],
    ) -> set[str]:
        """Return configured field set, preserving an explicit empty list."""
        value = config.get(key)
        return set(value) if value is not None else set(default)

    @staticmethod
    def _load_rules(config_path: Optional[str | Path]) -> dict:
        """Load comparison rules from YAML, falling back to defaults if absent."""
        path = Path(config_path) if config_path is not None else DEFAULT_RULES_PATH
        if config_path is None and not path.exists():
            logger.warning("Comparison rules file not found at %s; using defaults", path)
            return {}
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def compare(
        self,
        extraction: ExtractionResult,
        record: LoanCorrectionRecord,
    ) -> list[FieldComparison]:
        """Compare all extracted fields against the loan correction record."""
        comparisons: list[FieldComparison] = []

        record_fields = self._record_to_fields(record)

        for extracted_field in extraction.fields:
            field_name = extracted_field.field_name
            doc_value = extracted_field.field_value

            record_value = record_fields.get(field_name)
            if record_value is None:
                continue

            comparison = self._compare_field(field_name, doc_value, record_value)
            comparisons.append(comparison)

        logger.info(
            "Comparison complete for correction %s: %d fields, %d mismatches",
            record.correction_id,
            len(comparisons),
            sum(1 for c in comparisons if not c.is_match),
        )
        return comparisons

    def _compare_field(
        self,
        field_name: str,
        doc_value: str,
        record_value: str,
    ) -> FieldComparison:
        """Route a field comparison to the appropriate comparator."""
        if field_name in self.exact_match_fields:
            return self.field_comparator.compare(field_name, doc_value, record_value)
        if field_name in self.name_fields:
            similarity = self.fuzzy_comparator.compare_names(doc_value, record_value)
            is_match = similarity >= self.name_threshold
        elif field_name in self.address_fields:
            similarity = self.fuzzy_comparator.compare_addresses(doc_value, record_value)
            is_match = similarity >= self.address_threshold
        elif field_name in self.amount_fields:
            is_match, similarity = self.amount_comparator.compare_amounts(
                doc_value, record_value
            )
        elif field_name in self.rate_fields:
            is_match, similarity = self.amount_comparator.compare_rates(
                doc_value, record_value
            )
        else:
            result = self.field_comparator.compare(field_name, doc_value, record_value)
            return result

        severity: Optional[MismatchSeverity] = None
        if not is_match:
            severity = (
                MismatchSeverity.CRITICAL
                if field_name in self.critical_fields
                else MismatchSeverity.WARNING
            )

        return FieldComparison(
            field_name=field_name,
            document_value=doc_value,
            record_value=record_value,
            is_match=is_match,
            similarity_score=similarity,
            mismatch_severity=severity,
        )

    @staticmethod
    def _record_to_fields(record: LoanCorrectionRecord) -> dict[str, str]:
        """Flatten a loan correction record into a field-name → value map."""
        fields: dict[str, str] = {
            "loan_number": record.loan_number,
            "borrower_name": record.borrower_name,
            "property_address": record.property_address,
        }
        if record.loan_amount is not None:
            fields["loan_amount"] = str(record.loan_amount)
        if record.interest_rate is not None:
            fields["interest_rate"] = str(record.interest_rate)
        if record.maturity_date is not None:
            fields["maturity_date"] = record.maturity_date.isoformat()

        # The proposed value maps to the correction-specific field
        fields[record.correction_type.value] = record.proposed_value
        return fields

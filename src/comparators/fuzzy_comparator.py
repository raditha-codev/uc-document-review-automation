"""Fuzzy matching for name and address fields."""

from enum import Enum
import logging
from pathlib import Path
import re
from typing import Optional
import unicodedata

import yaml

logger = logging.getLogger(__name__)

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "comparison_rules.yaml"


class NameMatchStrategy(str, Enum):
    """Supported similarity strategies for person name matching."""

    JACCARD = "jaccard"
    LEVENSHTEIN = "levenshtein"
    TOKEN_SORT_LEVENSHTEIN = "token_sort_levenshtein"

# Common address abbreviation mappings
ADDRESS_ABBREVIATIONS: dict[str, str] = {
    "street": "st",
    "avenue": "ave",
    "boulevard": "blvd",
    "drive": "dr",
    "lane": "ln",
    "road": "rd",
    "court": "ct",
    "place": "pl",
    "circle": "cir",
    "apartment": "apt",
    "suite": "ste",
    "building": "bldg",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
}

# Common name prefixes/suffixes to strip
NAME_NOISE = {"mr", "mrs", "ms", "dr", "jr", "sr", "ii", "iii", "iv"}

# Unambiguous person-name abbreviations (single-letter initials intentionally excluded)
NAME_ABBREVIATIONS: dict[str, str] = {
    "wm": "william",
    "robt": "robert",
    "chas": "charles",
    "thos": "thomas",
    "jas": "james",
    "edw": "edward",
    "benj": "benjamin",
    "eliz": "elizabeth",
    "richd": "richard",
    "danl": "daniel",
    "saml": "samuel",
    "nathl": "nathaniel",
    "geo": "george",
    "jos": "joseph",
}


# Maximum similarity score when an unresolved single-letter initial is present
UNRESOLVED_INITIAL_MAX_SCORE = 0.80


class FuzzyComparator:
    """Specialized fuzzy matching for names and addresses."""

    def __init__(
        self,
        name_strategy: str | NameMatchStrategy = NameMatchStrategy.JACCARD,
    ) -> None:
        self.name_strategy = self._resolve_strategy(name_strategy)

    @classmethod
    def from_config(
        cls,
        config_path: Optional[str | Path] = None,
    ) -> "FuzzyComparator":
        """Create a FuzzyComparator configured from comparison_rules.yaml."""
        path = Path(config_path) if config_path is not None else DEFAULT_RULES_PATH
        if config_path is None and not path.exists():
            logger.warning(
                "Comparison rules file not found at %s; using default strategy '%s'",
                path,
                NameMatchStrategy.JACCARD.value,
            )
            return cls()

        with path.open("r", encoding="utf-8") as fh:
            rules = yaml.safe_load(fh) or {}

        field_rules = rules.get("field_rules") or {}
        fuzzy_match = field_rules.get("fuzzy_match") or {}
        name_cfg = fuzzy_match.get("name_fields") or {}
        strategy = name_cfg.get("strategy", NameMatchStrategy.JACCARD.value)
        return cls(name_strategy=strategy)

    def compare_names(
        self,
        name_a: str,
        name_b: str,
        strategy: Optional[str | NameMatchStrategy] = None,
    ) -> float:
        """Compare two person names using the configured similarity strategy."""
        resolved_strategy = (
            self._resolve_strategy(strategy)
            if strategy is not None
            else self.name_strategy
        )

        tokens_a = self._clean_name_tokens(name_a)
        tokens_b = self._clean_name_tokens(name_b)

        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0

        if resolved_strategy == NameMatchStrategy.LEVENSHTEIN:
            score = self._levenshtein_similarity(
                " ".join(tokens_a), " ".join(tokens_b)
            )
            return self._cap_unresolved_initial_score(score, tokens_a, tokens_b)
        if resolved_strategy == NameMatchStrategy.TOKEN_SORT_LEVENSHTEIN:
            score = self._levenshtein_similarity(
                " ".join(sorted(tokens_a)), " ".join(sorted(tokens_b))
            )
            return self._cap_unresolved_initial_score(score, tokens_a, tokens_b)

        return self._jaccard_token_similarity(tokens_a, tokens_b)

    @staticmethod
    def _cap_unresolved_initial_score(
        score: float,
        tokens_a: list[str],
        tokens_b: list[str],
    ) -> float:
        """Cap score below auto-approval when an unresolved single-letter initial exists."""
        initials_a = {t for t in tokens_a if len(t) == 1}
        initials_b = {t for t in tokens_b if len(t) == 1}
        if initials_a ^ initials_b:
            return min(score, UNRESOLVED_INITIAL_MAX_SCORE)
        return score

    @staticmethod
    def _resolve_strategy(
        strategy: str | NameMatchStrategy,
    ) -> NameMatchStrategy:
        """Validate and normalize a name matching strategy."""
        if isinstance(strategy, NameMatchStrategy):
            return strategy
        if isinstance(strategy, str):
            try:
                return NameMatchStrategy(strategy.strip().lower())
            except ValueError:
                pass
        valid = ", ".join(s.value for s in NameMatchStrategy)
        raise ValueError(
            f"Unsupported name matching strategy: {strategy!r}. Valid options: {valid}"
        )

    @staticmethod
    def _jaccard_token_similarity(
        tokens_a: list[str],
        tokens_b: list[str],
    ) -> float:
        """Compute Jaccard similarity over sets of normalized name tokens."""
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        intersection = set_a & set_b
        union = set_a | set_b
        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _levenshtein_distance(a: str, b: str) -> int:
        """Compute Levenshtein edit distance between two strings."""
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)

        if len(a) < len(b):
            a, b = b, a

        previous_row = list(range(len(b) + 1))
        for i, ch_a in enumerate(a, start=1):
            current_row = [i]
            for j, ch_b in enumerate(b, start=1):
                insertions = previous_row[j] + 1
                deletions = current_row[j - 1] + 1
                substitutions = previous_row[j - 1] + (ch_a != ch_b)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]

    @classmethod
    def _levenshtein_similarity(cls, a: str, b: str) -> float:
        """Compute normalized Levenshtein similarity in [0.0, 1.0]."""
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        max_len = max(len(a), len(b))
        distance = cls._levenshtein_distance(a, b)
        return 1.0 - (distance / max_len)

    def compare_addresses(self, addr_a: str, addr_b: str) -> float:
        """Compare two addresses with abbreviation normalization."""
        norm_a = self._normalize_address(addr_a)
        norm_b = self._normalize_address(addr_b)

        if norm_a == norm_b:
            return 1.0

        tokens_a = set(norm_a.split())
        tokens_b = set(norm_b.split())
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b

        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _clean_name_tokens(name: str) -> list[str]:
        """Tokenize a name, stripping accents/noise words and expanding abbreviations."""
        normalized = unicodedata.normalize("NFKD", name)
        ascii_name = "".join(
            ch for ch in normalized if not unicodedata.combining(ch)
        )
        tokens = re.findall(r"[a-z]+", ascii_name.lower())
        return [
            NAME_ABBREVIATIONS.get(t, t)
            for t in tokens
            if t not in NAME_NOISE
        ]

    @staticmethod
    def _normalize_address(address: str) -> str:
        """Normalize an address by expanding/collapsing abbreviations."""
        addr = address.lower().strip()
        # Remove punctuation
        addr = re.sub(r"[.,#]", " ", addr)
        addr = " ".join(addr.split())

        # Expand abbreviations to canonical short form
        for full, abbr in ADDRESS_ABBREVIATIONS.items():
            addr = re.sub(rf"\b{full}\b", abbr, addr)
            # Also collapse the abbreviated form
            addr = re.sub(rf"\b{abbr}\.\b", abbr, addr)

        return addr

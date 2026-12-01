"""Deterministic query-unit extraction used by MUSTER.

This implementation uses lexical rules, not a POS or dependency parser.
"""

from __future__ import annotations

from functools import lru_cache
import re

import numpy as np


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be been being by can did do does for from had has have "
    "how if in into is it its may of on or shall should than that the their then "
    "there these they this those to under was were what when where which who why "
    "will with would".split()
)
RELATION_WORDS = frozenset(
    "after against among before between during except for from in into near of "
    "on over through to under versus via with without manages supports requires "
    "includes contains remains reports provides identifies".split()
)


def stable_unique(values):
    """Return values in first-seen order without duplicates."""
    return list(dict.fromkeys(values))


class CorpusTextCache:
    """Shared OCR tokenization cache."""

    def __init__(self, texts):
        self.texts = texts

    @lru_cache(maxsize=None)
    def page_tokens(self, page: str):
        sequence = tuple(TOKEN_PATTERN.findall(self.texts[page].lower()))
        return sequence, frozenset(sequence)

    @lru_cache(maxsize=None)
    def line_sets(self, page: str):
        lines = []
        raw_lines = self.texts[page].splitlines()
        for index, line in enumerate(raw_lines):
            tokens = frozenset(TOKEN_PATTERN.findall(line.lower()))
            if tokens:
                lines.append(tokens)
            if index + 1 < len(raw_lines):
                pair = frozenset(
                    TOKEN_PATTERN.findall((line + " " + raw_lines[index + 1]).lower())
                )
                if pair:
                    lines.append(pair)
        return tuple(lines)


def make_salient(texts, idf, limit: int = 128):
    """Create the production top-IDF page-token lookup."""

    @lru_cache(maxsize=None)
    def salient(page: str):
        tokens = set(TOKEN_PATTERN.findall(texts[page].lower()))
        return frozenset(
            sorted(tokens, key=lambda token: (-idf.get(token, 0.0), token))[:limit]
        )

    return salient


class StructuredEvidence:
    """Training-free typed query units and OCR page support."""

    def __init__(self, query, idf, texts, salient=None, mode="typed",
                 bridge_weight=0.0, text_cache=None):
        if mode not in {"phrase", "typed"}:
            raise ValueError(f"unknown mode: {mode}")
        self.query = query
        self.idf = idf
        self.texts = texts
        self.salient = salient or make_salient(texts, idf)
        self.text_cache = text_cache or CorpusTextCache(texts)
        self.mode = mode
        self.bridge_weight = float(bridge_weight)
        self.units = self._extract_units()
        self.total_weight = sum(unit[2] for unit in self.units) or 1.0
        self.unit_weights = np.asarray([unit[2] for unit in self.units], dtype=np.float64)
        self.unit_token_sets = tuple(frozenset(unit[1]) for unit in self.units)
        self.multi_unit = np.asarray([len(unit[1]) > 1 for unit in self.units], dtype=np.bool_)

    def _extract_units(self):
        raw = TOKEN_PATTERN.findall(self.query.lower())
        query_tokens = stable_unique(raw)
        content = [token for token in raw if token not in STOPWORDS and
                   (len(token) > 1 or token.isdigit())]
        units = {}

        def add(kind, tokens, multiplier):
            tokens = tuple(stable_unique(tokens))
            if not tokens:
                return
            base_weight = sum(max(0.05, float(self.idf.get(token, 0.0)))
                              for token in tokens)
            key = (kind, tokens)
            units[key] = max(units.get(key, 0.0), multiplier * base_weight)

        token_multiplier = 1.0 if self.mode == "phrase" else 0.35
        for token in query_tokens:
            add("token", (token,), token_multiplier)

        # N-grams use adjacency after stopword removal. Overlaps are retained.
        for left, right in zip(content, content[1:]):
            add("phrase", (left, right), 0.90 if self.mode == "phrase" else 1.15)
        for index in range(max(0, len(content) - 2)):
            add("phrase3", tuple(content[index:index + 3]),
                0.55 if self.mode == "phrase" else 0.85)

        if self.mode == "typed":
            original_words = re.findall(r"[A-Za-z0-9]+", self.query)
            lowered = [word.lower() for word in original_words]
            for index, word in enumerate(original_words):
                token = word.lower()
                typed = any(char.isdigit() for char in word) or (
                    len(word) >= 2 and word.isupper()
                )
                if not typed:
                    continue
                neighborhood = [token]
                for offset in (-1, 1):
                    neighbor_index = index + offset
                    if 0 <= neighbor_index < len(lowered):
                        neighbor = lowered[neighbor_index]
                        if neighbor not in STOPWORDS:
                            neighborhood.append(neighbor)
                            break
                add("constraint", neighborhood, 1.45)

            for index, token in enumerate(raw):
                if token not in RELATION_WORDS:
                    continue
                left = next((value for value in reversed(raw[:index])
                             if value not in STOPWORDS), None)
                right = next((value for value in raw[index + 1:]
                              if value not in STOPWORDS), None)
                if left and right and left != right:
                    add("relation", (left, token, right), 1.35)

            rare = sorted(stable_unique(content),
                          key=lambda token: (-float(self.idf.get(token, 0.0)), token))[:6]
            if len(rare) >= 2:
                add("bridge", (rare[0], rare[1]), 1.20)
            if len(rare) >= 4:
                add("bridge", (rare[2], rare[3]), 0.90)

        # The key is (type, token sequence). Cross-type overlaps remain.
        return tuple((kind, tokens, weight)
                     for (kind, tokens), weight in sorted(units.items()))

    def page_tokens(self, page):
        return self.text_cache.page_tokens(page)

    def line_sets(self, page):
        return self.text_cache.line_sets(page)

    @lru_cache(maxsize=None)
    def support(self, page, unit_index):
        kind, tokens, _ = self.units[unit_index]
        _, token_set = self.page_tokens(page)
        if len(tokens) == 1:
            return 1.0 if tokens[0] in self.salient(page) else 0.0
        required = set(tokens)
        if not required <= token_set:
            return 0.0
        if any(required <= line for line in self.line_sets(page)):
            return 1.0
        return 0.65 if kind != "constraint" else 0.80

    @lru_cache(maxsize=None)
    def support_vector(self, page):
        vector = np.fromiter((self.support(page, index)
                              for index in range(len(self.units))),
                             dtype=np.float64, count=len(self.units))
        vector.setflags(write=False)
        return vector

    @lru_cache(maxsize=None)
    def _components_cached(self, pages):
        union_tokens = set()
        for page in pages:
            union_tokens.update(self.page_tokens(page)[1])
        if pages:
            matrix = np.stack([self.support_vector(page) for page in pages])
            unit_coverage = 1.0 - np.prod(1.0 - matrix, axis=0)
            full_on_one_page = np.any(matrix >= 0.65, axis=0)
        else:
            unit_coverage = np.zeros(len(self.units), dtype=np.float64)
            full_on_one_page = np.zeros(len(self.units), dtype=np.bool_)
        collective = np.fromiter((tokens <= union_tokens for tokens in self.unit_token_sets),
                                 dtype=np.bool_, count=len(self.units))
        unit_coverage = np.maximum(unit_coverage, collective.astype(np.float64) * 0.85)
        covered = float(np.dot(self.unit_weights, unit_coverage))
        split_mask = self.multi_unit & collective & ~full_on_one_page
        split = float(np.sum(self.unit_weights[split_mask]))
        return covered / self.total_weight, split / self.total_weight

    def components(self, pages):
        return self._components_cached(tuple(sorted(pages)))

    def score(self, pages):
        covered, split = self._components_cached(tuple(sorted(pages)))
        return (1.0 - self.bridge_weight) * covered + self.bridge_weight * split

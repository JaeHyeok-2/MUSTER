"""Retriever-agnostic residual evidence objective and graph decisions.

All three decisions use one set objective: graph traversal, auxiliary-route
acquisition, and final evidence selection.

    E_res(S, q) = T(S, q) + (1 - T(S, q)) V(S, q)
    Gain(c | S, q) = E_res(S union c, q) - E_res(S, q)
    Utility(c | S, q) = Gain(c | S, q) + beta StructuralPrior(c)

``linear`` fusion is retained only as the controlled ablation/reference mode.
The implementation contains no retriever-specific exception.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import torch.nn.functional as F


EPSILON = 1e-9


def stable_unique(values):
    """Return values in first-seen order without duplicates."""
    return list(dict.fromkeys(values))


class TextCoverage:
    """IDF-weighted query-token coverage over an evidence set."""

    def __init__(self, query, texts, token_pattern, idf):
        self.texts = texts
        self.token_pattern = token_pattern
        self.query_tokens = frozenset(token_pattern.findall(query.lower()))
        weights = {
            token: max(0.0, float(idf.get(token, 0.0)))
            for token in self.query_tokens
        }
        if sum(weights.values()) <= EPSILON:
            weights = {token: 1.0 for token in self.query_tokens}
        self.weights = weights
        self.total = sum(weights.values()) or 1.0

    @lru_cache(maxsize=None)
    def page_tokens(self, page):
        return frozenset(self.token_pattern.findall(self.texts[page].lower()))

    @lru_cache(maxsize=None)
    def _score(self, pages):
        covered = set()
        for page in pages:
            covered.update(self.query_tokens & self.page_tokens(page))
        return sum(self.weights[token] for token in covered) / self.total

    def score(self, pages):
        return float(self._score(tuple(sorted(set(pages)))))


class VisualCoverage:
    """Query-token coverage supported by rendered-page region embeddings.

    Query and page-region tokens are cosine-normalized offline. Per-query-token
    support is min-max normalized on a gold-free calibration pool. Token mass is
    proportional to empirical contrast, with a uniform fallback only when all
    tokens have zero contrast.
    """

    def __init__(self, index, uid, calibration_pages):
        self.index = index
        self.uid = uid
        self.query = F.normalize(
            index.query_tokens[uid].to(index.device, dtype=torch.float16).float(),
            p=2,
            dim=1,
        ).to(torch.float16)
        self.query_global = F.normalize(
            self.query.float().mean(dim=0, keepdim=True), p=2, dim=1
        ).squeeze(0).to(torch.float16)
        self.raw_cache = {}
        self.support_cache = {}
        self.neighbor_cache = {}
        self.set_cache = {tuple(): 0.0}
        pages = stable_unique(
            page for page in calibration_pages if page in index.page_index
        )
        if not pages:
            raise ValueError(f"empty visual calibration pool for {uid}")
        self._ensure_raw(pages)
        matrix = torch.stack([self.raw_cache[page] for page in pages]).float()
        self.lower = matrix.min(dim=0).values
        self.upper = matrix.max(dim=0).values
        normalized = torch.clamp(
            (matrix - self.lower) / (self.upper - self.lower + EPSILON), 0.0, 1.0
        )
        weights = normalized.std(dim=0, unbiased=False)
        if float(weights.sum().item()) <= EPSILON:
            weights = torch.ones_like(weights)
        self.weights = weights / weights.sum().clamp_min(EPSILON)

    def _ensure_raw(self, pages):
        missing = [page for page in pages if page not in self.raw_cache]
        if not missing:
            return
        indices = torch.tensor(
            [self.index.page_index[page] for page in missing],
            dtype=torch.long,
            device=self.index.device,
        )
        regions = self.index.page_tokens.index_select(0, indices)
        raw = torch.einsum("qd,pnd->pqn", self.query, regions).max(dim=2).values.float()
        for page, vector in zip(missing, raw):
            self.raw_cache[page] = vector

    def ensure(self, pages):
        pages = stable_unique(pages)
        self._ensure_raw(pages)
        for page in pages:
            if page not in self.support_cache:
                self.support_cache[page] = torch.clamp(
                    (self.raw_cache[page] - self.lower)
                    / (self.upper - self.lower + EPSILON),
                    0.0,
                    1.0,
                )

    def score(self, pages):
        key = tuple(sorted(set(pages)))
        if key in self.set_cache:
            return self.set_cache[key]
        if not key:
            return 0.0
        self.ensure(key)
        coverage = torch.stack(
            [self.support_cache[page] for page in key]
        ).max(dim=0).values
        value = float((coverage * self.weights).sum().item())
        self.set_cache[key] = value
        return value

    def query_neighbors(self, source, count):
        """Return gold-free, query-ranked visual proposals in the source document."""
        key = (source, int(count))
        if key in self.neighbor_cache:
            return self.neighbor_cache[key]
        document = source.rsplit("::", 1)[0]
        indices = self.index.document_tensors[document]
        matrix = self.index.page_vectors.index_select(0, indices)
        query_scores = (matrix @ self.query_global).float()
        source_vector = self.index.page_vectors[self.index.page_index[source]]
        source_scores = (matrix @ source_vector).float()
        position = (indices == self.index.page_index[source]).nonzero(as_tuple=False)
        if len(position):
            query_scores[position[0, 0]] = -1e9
        take = min(int(count), max(0, len(indices) - 1))
        if take <= 0:
            return []
        values, positions = torch.topk(query_scores, take)
        output = []
        for value, offset in zip(values.cpu().tolist(), positions.cpu().tolist()):
            page = self.index.page_ids[int(indices[offset].item())]
            output.append((page, float(value), float(source_scores[offset].item())))
        self.neighbor_cache[key] = output
        return output


@dataclass(frozen=True)
class UnifiedObjective:
    """One evidence-set objective shared by every decision stage."""

    modality_weight: float = 0.0
    structural_weight: float = 0.25
    fusion: str = "residual_noisy_or"

    def evidence_score(self, pages, text_state, visual_state):
        text = text_state.score(pages)
        if self.fusion == "residual_noisy_or":
            visual = visual_state.score(pages)
            value = text + (1.0 - text) * visual
            return float(value), float(text), float(visual)
        if self.fusion != "linear":
            raise ValueError(f"unknown evidence fusion: {self.fusion}")
        if self.modality_weight <= 0.0:
            return float(text), float(text), 0.0
        visual = visual_state.score(pages)
        if self.modality_weight >= 1.0:
            return float(visual), float(text), float(visual)
        value = (1.0 - self.modality_weight) * text + self.modality_weight * visual
        return float(value), float(text), float(visual)

    def evaluate(self, candidate_pages, selected, priors, text_state, visual_state):
        selected = stable_unique(selected)
        selected_set = set(selected)
        novel = [
            page for page in stable_unique(candidate_pages) if page not in selected_set
        ]
        if not novel:
            return {
                "utility": float("-inf"),
                "gain": 0.0,
                "text_gain": 0.0,
                "visual_gain": 0.0,
                "structural_prior": 0.0,
            }
        before, text_before, visual_before = self.evidence_score(
            selected, text_state, visual_state
        )
        after, text_after, visual_after = self.evidence_score(
            selected + novel, text_state, visual_state
        )
        structural = sum(float(priors.get(page, 0.0)) for page in novel) / len(novel)
        gain = max(0.0, after - before)
        return {
            "utility": float(gain + self.structural_weight * structural),
            "gain": float(gain),
            "text_gain": float(max(0.0, text_after - text_before)),
            "visual_gain": float(max(0.0, visual_after - visual_before)),
            "structural_prior": float(structural),
        }


def edge_reliability(edge_score):
    """Map every graph edge score onto the common [0, 1] reliability scale."""
    return max(0.0, min(1.0, float(edge_score)))


def traverse_route(
    *,
    seed,
    seed_prior,
    context,
    graph,
    objective,
    text_state,
    visual_state,
    proposal_state=None,
    retrieval_prior=None,
    page_prior=None,
    route_horizon,
    visual_neighbor_count,
    decision_policy="residual",
    minimum_gain=None,
):
    """Best-first graph traversal under residual or static pointwise utility.

    ``pointwise`` is a controlled naive-policy ablation: every frontier page is
    scored as a singleton and therefore never receives credit for filling a gap
    in the current evidence set.  The candidate graph and representation stay
    unchanged.
    """
    if decision_policy not in ("residual", "pointwise"):
        raise ValueError(f"unknown decision policy: {decision_policy}")
    proposal_state = proposal_state or visual_state
    retrieval_prior = retrieval_prior or {}
    page_prior = page_prior or (lambda page, path_prior: path_prior)
    selected = [seed]
    selected_set = {seed}
    path_priors = {seed: edge_reliability(seed_prior)}
    priors = {seed: float(page_prior(seed, path_priors[seed]))}
    trace = []
    while len(selected) < route_horizon:
        candidates = {}
        for source in selected:
            source_prior = path_priors[source]
            edges = list(graph["outgoing"].get(source, ()))
            edges.extend(
                {
                    "source_page": source,
                    "target_page": target,
                    "edge_type": "visual",
                    "edge_score": source_similarity,
                    "query_score": query_score,
                }
                for target, query_score, source_similarity in proposal_state.query_neighbors(
                    source, visual_neighbor_count
                )
            )
            for edge in edges:
                target = edge["target_page"]
                if target in selected_set:
                    continue
                path_prior = max(
                    source_prior * edge_reliability(edge["edge_score"]),
                    edge_reliability(retrieval_prior.get(target, 0.0)),
                )
                row = {
                    "source": source,
                    "target": target,
                    "edge_type": edge["edge_type"],
                    "edge_score": float(edge["edge_score"]),
                    "path_prior": float(path_prior),
                }
                previous = candidates.get(target)
                if previous is None or path_prior > previous["path_prior"]:
                    candidates[target] = row
        if not candidates:
            break
        rows = []
        evidence_context = (
            stable_unique(list(context) + selected)
            if decision_policy == "residual"
            else []
        )
        for target, row in candidates.items():
            candidate_prior = float(page_prior(target, row["path_prior"]))
            result = objective.evaluate(
                [target],
                evidence_context,
                {target: candidate_prior},
                text_state,
                visual_state,
            )
            if minimum_gain is not None and result['gain'] < minimum_gain:
                continue
            rows.append(
                (result["utility"], result["gain"], row["path_prior"], target, row, result)
            )
        if not rows:
            break
        rows.sort(key=lambda value: (-value[0], -value[1], -value[2], value[3]))
        _, _, _, target, row, result = rows[0]
        selected.append(target)
        selected_set.add(target)
        path_priors[target] = row["path_prior"]
        priors[target] = float(page_prior(target, row["path_prior"]))
        trace.append({"page": target, **row, **result})
    return {
        "seed": seed,
        "pages": selected,
        "priors": priors,
        "path_priors": path_priors,
        "trace": trace,
    }


def greedy_select(
    pool,
    priors,
    objective,
    text_state,
    visual_state,
    budget,
    decision_policy="residual",
    retrieval_priors=None,
    retrieval_weight=0.0,
    retrieval_gate_temperature=0.0,
    retrieval_tie_tolerance=0.0,
):
    """Select evidence with residual gain or a static singleton score.

    ``retrieval_priors`` is an optional diagnostic term for testing whether a
    minimal native-retrieval prior prevents the unified selector from
    discarding already-correct evidence.  The default is exactly the original
    selector (weight zero), so existing experiments are unchanged.
    """
    if decision_policy not in ("residual", "pointwise"):
        raise ValueError(f"unknown decision policy: {decision_policy}")
    if retrieval_weight < 0.0:
        raise ValueError("retrieval_weight must be nonnegative")
    if retrieval_gate_temperature < 0.0:
        raise ValueError("retrieval_gate_temperature must be nonnegative")
    if retrieval_tie_tolerance < 0.0:
        raise ValueError("retrieval_tie_tolerance must be nonnegative")
    retrieval_priors = retrieval_priors or {}
    selected = []
    trace = []
    pool = stable_unique(pool)
    while len(selected) < budget:
        selected_set = set(selected)
        remaining = [page for page in pool if page not in selected_set]
        if not remaining:
            break
        base_rows = []
        for page in remaining:
            evidence_context = selected if decision_policy == "residual" else []
            result = objective.evaluate(
                [page], evidence_context, priors, text_state, visual_state
            )
            base_rows.append((page, result))
        if retrieval_tie_tolerance > 0.0 and retrieval_priors:
            best_base = max(float(result["utility"]) for _, result in base_rows)
            shortlisted = [
                (page, result)
                for page, result in base_rows
                if float(result["utility"]) >= best_base - retrieval_tie_tolerance
            ]
            shortlisted.sort(
                key=lambda value: (
                    -float(retrieval_priors.get(value[0], 0.0)),
                    -float(value[1]["utility"]),
                    -float(value[1]["gain"]),
                    value[0],
                )
            )
            page, result = shortlisted[0]
            result = dict(result)
            result["base_utility"] = float(result["utility"])
            result["retrieval_prior"] = float(retrieval_priors.get(page, 0.0))
            result["retrieval_tie_tolerance"] = float(retrieval_tie_tolerance)
            result["retrieval_tie_candidates"] = len(shortlisted)
            selected.append(page)
            trace.append({"step": len(selected), "page": page, **result})
            continue
        gate = 1.0
        margin = 0.0
        if retrieval_weight > 0.0 and retrieval_gate_temperature > 0.0:
            ordered = sorted(
                (float(result["utility"]) for _, result in base_rows),
                reverse=True,
            )
            margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
            gate = math.exp(-max(0.0, margin) / retrieval_gate_temperature)
        rows = []
        for page, result in base_rows:
            if retrieval_weight > 0.0:
                result = dict(result)
                result["base_utility"] = float(result["utility"])
                result["retrieval_prior"] = float(retrieval_priors.get(page, 0.0))
                result["retrieval_gate"] = float(gate)
                result["retrieval_gate_margin"] = float(margin)
                result["utility"] = float(
                    result["utility"]
                    + retrieval_weight * gate * result["retrieval_prior"]
                )
            rows.append(
                (result["utility"], result["gain"], result["structural_prior"], page, result)
            )
        rows.sort(key=lambda value: (-value[0], -value[1], -value[2], value[3]))
        _, _, _, page, result = rows[0]
        selected.append(page)
        trace.append({"step": len(selected), "page": page, **result})
    return selected, trace


def beam_select(
    pool, priors, objective, text_state, visual_state, budget, width=2,
    retrieval_priors=None, retrieval_weight=0.0,
    decision_policy="residual", retrieval_gate_temperature=0.0, retrieval_tie_tolerance=0.0,
):
    """Compare a bounded number of evidence sets under the same static utility.

    Width is a search/compute budget. A greedy incumbent is retained so the
    returned objective cannot become worse merely from beam truncation.
    """
    if width < 1:
        raise ValueError("beam width must be positive")
    if decision_policy != "residual" or retrieval_gate_temperature or retrieval_tie_tolerance:
        raise ValueError("Beam selection requires a static residual objective")
    pool = stable_unique(pool)
    retrieval_priors = retrieval_priors or {}
    greedy, greedy_trace = greedy_select(pool, priors, objective, text_state, visual_state, budget,
        retrieval_priors=retrieval_priors, retrieval_weight=retrieval_weight)
    if width == 1:
        return greedy, greedy_trace

    def score(pages):
        evidence, _, _ = objective.evidence_score(pages, text_state, visual_state)
        return float(evidence + objective.structural_weight * sum(priors.get(page, 0) for page in pages)
                     + retrieval_weight * sum(retrieval_priors.get(page, 0) for page in pages))

    beams = [(0.0, [])]
    for _ in range(min(budget, len(pool))):
        states = {}
        for _, pages in beams:
            chosen = set(pages)
            for page in pool:
                if page in chosen:
                    continue
                candidate = pages + [page]
                key = tuple(sorted(candidate))
                if key not in states:
                    states[key] = (score(candidate), candidate)
        beams = sorted(states.values(), key=lambda item: (-item[0], tuple(item[1])))[:width]
    if not beams or beams[0][0] <= score(greedy) + EPSILON:
        return greedy, greedy_trace
    selected, trace, context = beams[0][1], [], []
    for page in selected:
        result = objective.evaluate([page], context, priors, text_state, visual_state)
        if retrieval_weight:
            result["retrieval_prior"] = float(retrieval_priors.get(page, 0))
            result["utility"] += retrieval_weight * result["retrieval_prior"]
        context.append(page)
        trace.append({"step": len(context), "page": page, "beam_width": width, **result})
    return selected, trace


def refine_selection(
    selected, pool, priors, objective, text_state, visual_state, max_swaps=1,
    retrieval_priors=None, retrieval_weight=0.0,
):
    """Improve the greedy set by fixed-budget one-page exchanges.

    The set objective is exactly the one whose marginal increments the static
    greedy selector uses: evidence coverage + beta*sum(structural priors),
    optionally + alpha*sum(native retrieval priors). No gold, new coefficient,
    or retriever-specific rule enters the exchange decision. max_swaps is a
    compute budget; the loop stops earlier when no improving exchange exists.
    """
    if max_swaps < 0 or retrieval_weight < 0:
        raise ValueError("swap budget and retrieval weight must be nonnegative")
    selected = stable_unique(selected)
    pool = stable_unique(pool)
    if not set(selected) <= set(pool):
        raise ValueError("selected pages must belong to the candidate pool")
    retrieval_priors = retrieval_priors or {}

    def score(pages):
        evidence, _, _ = objective.evidence_score(pages, text_state, visual_state)
        return float(evidence + objective.structural_weight * sum(priors.get(page, 0.0) for page in pages)
                     + retrieval_weight * sum(retrieval_priors.get(page, 0.0) for page in pages))

    trace = []
    if max_swaps == 0 or not selected:
        return selected, trace
    current = score(selected)
    for _ in range(max_swaps):
        remaining = sorted(set(pool) - set(selected))
        best = None
        for position, outgoing in enumerate(selected):
            context = selected[:position] + selected[position + 1:]
            for incoming in remaining:
                value = score(context + [incoming])
                delta = value - current
                # EPSILON is a floating-point comparison tolerance, not a tuned threshold.
                if delta > EPSILON and (best is None or delta > best[0] + EPSILON):
                    best = (delta, position, outgoing, incoming, value)
        if best is None:
            break
        delta, position, outgoing, incoming, after = best
        selected[position] = incoming
        trace.append({"step": len(trace) + 1, "outgoing": outgoing, "incoming": incoming,
                      "objective_before": current, "objective_after": after, "objective_delta": delta})
        current = after
    return selected, trace


def acquire_routes(
    *,
    base_evidence,
    routes,
    objective,
    text_state,
    visual_state,
    max_routes,
    decision_policy="residual",
    minimum_gain=None,
):
    """Create a route sequence with residual or context-free route utility."""
    if decision_policy not in ("residual", "pointwise"):
        raise ValueError(f"unknown decision policy: {decision_policy}")
    selected = stable_unique(base_evidence)
    remaining = list(routes)
    sequence = []
    while remaining and len(sequence) < max_routes:
        rows = []
        for route in remaining:
            evidence_context = selected if decision_policy == "residual" else []
            result = objective.evaluate(
                route["pages"],
                evidence_context,
                route["priors"],
                text_state,
                visual_state,
            )
            if minimum_gain is not None and result['gain'] < minimum_gain:
                continue
            rows.append((result["utility"], result["gain"], route["seed"], route, result))
        if not rows:
            break
        rows.sort(key=lambda value: (-value[0], -value[1], value[2]))
        _, _, _, route, result = rows[0]
        sequence.append({"seed": route["seed"], "route": route, **result})
        selected_set = set(selected)
        selected.extend(page for page in route["pages"] if page not in selected_set)
        remaining = [candidate for candidate in remaining if candidate is not route]
    return sequence


def prefix_by_threshold(sequence, threshold):
    """Stop dynamic acquisition at the first route below the global threshold."""
    output = []
    for row in sequence:
        if row["utility"] < threshold:
            break
        output.append(row)
    return output

"""Clean M=3/H=4/K=8 orchestration around the released objective."""

from __future__ import annotations

from collections import defaultdict

from .config import DEFAULT_CONFIG, MusterConfig
from .core import UnifiedObjective, greedy_select, stable_unique, traverse_route


def _merge_max(target, source):
    for page, value in source.items():
        target[page] = max(float(value), float(target.get(page, 0.0)))


def _filter_graph(graph, edge_types):
    allowed = set(edge_types)
    return {
        **graph,
        "outgoing": {
            source: [edge for edge in edges if edge["edge_type"] in allowed]
            for source, edges in graph.get("outgoing", {}).items()
        },
    }


def run_muster_query(
    *,
    initial_ranking,
    relevance,
    graph,
    text_state,
    visual_state,
    proposal_state=None,
    config: MusterConfig = DEFAULT_CONFIG,
):
    """Run one query with the paper's M=3/H=4/K=8 protocol.

    Inputs are query-local and gold-free. ``text_state`` and ``visual_state``
    expose ``score(pages)``. The proposal state additionally exposes
    ``query_neighbors(page, count)``.
    """

    config.validate()
    ranking = stable_unique(initial_ranking)
    if len(ranking) < config.initial_pool_k:
        raise ValueError(
            f"need at least {config.initial_pool_k} unique retrieved pages; got {len(ranking)}"
        )
    proposal_state = proposal_state or visual_state
    graph = _filter_graph(graph, config.edge_types)
    initial_pages = ranking[:config.initial_pool_k]
    seeds = ranking[:config.initial_seeds]

    document_mass = defaultdict(float)
    for page, score in relevance.items():
        document_mass[page.rsplit("::", 1)[0]] += float(score)
    document_max = max(document_mass.values(), default=1.0) or 1.0
    traversal_objective = UnifiedObjective(
        structural_weight=config.traversal_structural_weight,
        fusion=config.fusion,
    )

    def combined_prior(page, path_prior):
        retrieval_support = float(relevance.get(page, 0.0))
        document_support = document_mass[page.rsplit("::", 1)[0]] / document_max
        direct_support = traversal_objective.evidence_score(
            (page,), text_state, visual_state
        )[0]
        return float(
            (retrieval_support + document_support + float(path_prior) + direct_support)
            / 4.0
        )

    priors = {
        page: combined_prior(page, float(relevance.get(page, 0.0)))
        for page in initial_pages
    }
    routes = []
    global_context = []
    for seed in seeds:
        route = traverse_route(
            seed=seed,
            seed_prior=float(relevance.get(seed, 0.0)),
            context=global_context,
            graph=graph,
            objective=traversal_objective,
            text_state=text_state,
            visual_state=visual_state,
            proposal_state=proposal_state,
            retrieval_prior=None,
            page_prior=combined_prior,
            route_horizon=config.route_horizon,
            visual_neighbor_count=config.visual_neighbors,
            decision_policy="residual",
        )
        routes.append(route)
        global_context = stable_unique(global_context + route["pages"])
        _merge_max(priors, route["priors"])

    candidate_pool = stable_unique(
        initial_pages + [page for route in routes for page in route["pages"]]
    )
    final_objective = UnifiedObjective(
        structural_weight=config.final_structural_weight,
        fusion=config.fusion,
    )
    # Strict-gain final selection: beta=0 and no hidden prior tie-break.
    final_pages, final_trace = greedy_select(
        candidate_pool,
        {page: 0.0 for page in candidate_pool},
        final_objective,
        text_state,
        visual_state,
        config.final_k,
        decision_policy="residual",
    )
    return {
        "config": config.to_dict(),
        "initial_pages": initial_pages,
        "seeds": seeds,
        "routes": routes,
        "candidate_pool": candidate_pool,
        "final_pages": final_pages,
        "final_trace": final_trace,
    }

from collections.abc import Sequence

ScoredRanking = Sequence[tuple[str, float]]


def reciprocal_rank_fusion(
    lexical: Sequence[str], dense: Sequence[str], *, limit: int, k: int = 60,
) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in (lexical, dense):
        for rank, docid in enumerate(dict.fromkeys(ranking), start=1):
            scores[docid] = scores.get(docid, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda docid: (-scores[docid], docid))[:limit]


def min_max_scores(ranking: ScoredRanking) -> dict[str, float]:
    if not ranking:
        return {}
    low = min(score for _, score in ranking)
    high = max(score for _, score in ranking)
    if high == low:
        return dict.fromkeys((docid for docid, _ in ranking), 1.0)
    return {docid: (score - low) / (high - low) for docid, score in ranking}


def weighted_sum(
    lexical: ScoredRanking, dense: ScoredRanking, *, limit: int, alpha: float,
) -> list[str]:
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1")
    if alpha in (0, 1):
        ranking = dense if alpha == 1 else lexical
        return [docid for docid, _ in ranking[:limit]]

    scores = {docid: (1 - alpha) * score for docid, score in min_max_scores(lexical).items()}
    for docid, score in min_max_scores(dense).items():
        scores[docid] = scores.get(docid, 0.0) + alpha * score
    return sorted(scores, key=lambda docid: (-scores[docid], docid))[:limit]

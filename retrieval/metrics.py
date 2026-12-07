from collections.abc import Mapping, Sequence
from math import log2

KS = (5, 10, 20)
Qrels = dict[str, dict[str, int]]


def retrieval_metrics(
    rankings: Mapping[str, Sequence[str]],
    qrels: Qrels,
    relevant_grade: int = 1,
) -> dict[str, float]:
    totals = {f"{metric}@{k}": 0.0 for metric in ("recall", "mrr", "ndcg") for k in KS}
    if not qrels:
        raise ValueError("No judged queries")
    for qid, judgments in qrels.items():
        relevant = {doc for doc, grade in judgments.items() if grade >= relevant_grade}
        ideal = sorted((max(0, grade) for grade in judgments.values()), reverse=True)
        retrieved = list(dict.fromkeys(rankings[qid]))[:max(KS)]
        for k in KS:
            hits = [i for i, doc in enumerate(retrieved[:k], start=1) if doc in relevant]
            dcg = sum(
                max(0, judgments.get(doc, 0)) / log2(i + 1)
                for i, doc in enumerate(retrieved[:k], start=1)
            )
            idcg = sum(grade / log2(i + 1) for i, grade in enumerate(ideal[:k], start=1))
            totals[f"recall@{k}"] += len(hits) / len(relevant) if relevant else 0
            totals[f"mrr@{k}"] += 1 / hits[0] if hits else 0
            totals[f"ndcg@{k}"] += dcg / idcg if idcg else 0
    return {key: value / len(qrels) for key, value in totals.items()}

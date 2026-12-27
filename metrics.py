"""Ranking metrics and the cluster bootstrap."""
import numpy as np


def ndcg_at_k(ranked_ids, grades, k=10):
    """trec_eval nDCG: linear gain, log2 discount, unjudged documents count as zero."""
    discount = 1 / np.log2(np.arange(2, k + 2))
    gains = [max(grades.get(d, 0), 0) for d in ranked_ids[:k]]
    ideal = sorted((max(g, 0) for g in grades.values()), reverse=True)[:k]
    best = float(np.dot(ideal, discount[:len(ideal)]))
    return float(np.dot(gains, discount[:len(gains)])) / best if best else 0.0


def win_rate(score, control_scores):
    """Share of controls scored below this document; ties count half. 0.5 means no difference."""
    c = np.asarray(control_scores)
    return float(np.mean((score > c) + 0.5 * (score == c)))


def rank_in(score, other_scores):
    """1-based rank of a score among the others; ties share the middle position."""
    o = np.asarray(other_scores)
    return 1 + float(np.sum(o > score)) + 0.5 * float(np.sum(o == score))


def cluster_bootstrap(values, clusters, stat=np.mean, reps=10_000, seed=0):
    """Estimate and 95% percentile interval, resampling whole clusters (topics or papers)."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    groups = [values[clusters == c] for c in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    draws = [stat(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
             for _ in range(reps)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(stat(values)), "low": float(low), "high": float(high)}

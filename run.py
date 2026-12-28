"""Reproduce everything: download, audit, ranking test, figure, and the main table."""
import json
import time

import audit
import download
import plot
import rank
from audit import RESULTS


def main():
    start = time.time()
    for step in (download.main, audit.run, rank.run, plot.run):
        t = time.time()
        step()
        print(f"-- {step.__module__} took {(time.time() - t) / 60:.1f} min", flush=True)
    print("\nbenchmark             documents  retracted  unmarked  unmarked+retracted before release")
    for name, p in json.loads((RESULTS / "prevalence.json").read_text()).items():
        print(f"{name:<20} {p['documents']:>10,} {p['retracted_exact']:>10} {p['unmarked']:>9} "
              f"{p['unmarked_and_retracted_before_freeze']:>12}")
    r = json.loads((RESULTS / "ranking.json").read_text())
    print("\nretriever  P(retracted outscores matched paper) [95% CI]   nDCG@10 before -> after")
    for name, m in r["matched"].items():
        w, n = m["win_rate_by_topic"], r["rerank"][name]
        print(f"{name:<10} {w['estimate']:.3f} [{w['low']:.3f}, {w['high']:.3f}] {'':<18} {n['ndcg_before']:.4f} -> {n['ndcg_after']:.4f}")
    print(f"\ntotal {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()

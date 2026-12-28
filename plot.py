"""Draw results/figure.png from the two result files."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit import RESULTS

BLUE, GREY = "#2563a8", "#b8c4d0"


def run():
    prevalence = json.loads((RESULTS / "prevalence.json").read_text())
    ranking = json.loads((RESULTS / "ranking.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})

    names = list(prevalence)[::-1]
    for y, n in enumerate(names):
        p = prevalence[n]
        hidden = 1000 * p["unmarked"] / p["documents"]
        a.barh(y, hidden, color=BLUE, height=0.6, label="no marker in the text we read" if y == 0 else None)
        a.barh(y, p["per_1000"] - hidden, left=hidden, color=GREY, height=0.6, label="marked" if y == 0 else None)
        a.text(p["per_1000"] + 0.03, y, f"{p['retracted_exact']} of {p['documents']:,}", va="center", fontsize=9)
    a.set_yticks(range(len(names)), names)
    a.set_xlim(0, 2.5)
    a.set_xlabel("retracted documents per 1,000 (DOI or PMID match)")
    a.set_title("Retracted papers in each benchmark", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=8, loc="center right")

    systems = list(ranking["matched"])[::-1]
    for y, n in enumerate(systems):
        w = ranking["matched"][n]["win_rate_by_topic"]
        b.plot([w["low"], w["high"]], [y, y], color=BLUE, lw=2)
        b.plot(w["estimate"], y, "o", color=BLUE, ms=8)
        b.text(w["estimate"], y + 0.16, f"{w['estimate']:.2f}", ha="center", fontsize=9)
    b.axvline(0.5, color="#666", lw=1, ls="--")
    b.set_yticks(range(len(systems)), systems)
    b.set_ylim(-0.5, len(systems) - 0.3)
    b.set_xlim(0.2, 0.8)
    b.set_xlabel("chance a retracted paper outscores a matched paper\n(0.5 = ranked alike; line = 95% interval over topics)")
    b.set_title(f"Ranking in TREC-COVID, {ranking['pairs']} topic-paper pairs", loc="left", fontsize=11)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure.png", dpi=160)


if __name__ == "__main__":
    run()

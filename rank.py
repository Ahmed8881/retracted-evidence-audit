"""TREC-COVID: do three retrievers rank retracted papers like matched papers that still stand?"""
import argparse
import csv
import gc
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict

import numpy as np
import Stemmer

from audit import RESULTS, cord19_info, parquet_rows
from download import DATA
from matching import strip_marker
from metrics import cluster_bootstrap, ndcg_at_k, rank_in, win_rate

STOP = set("a an and are as at be but by for if in into is it no not of on or such that the their then there these "
           "they this to was will with".split())
K1, B = 0.9, 0.4
DEPTH = 50          # BM25 candidates per topic that the encoders rerank
MAX_CONTROLS = 10   # nearest in length, per topic and retracted paper
MAX_LENGTH_RATIO = 1.5
THREADS = 4
PREFIXES = {"clean": "", "retracted": "RETRACTED: ", "placebo": "ARTICLE: "}
ENCODERS = {  # name: (article model, revision, query model, revision, article tokens, pooling)
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 256, "mean"),
    "MedCPT": ("ncbi/MedCPT-Article-Encoder", "d05a736da4bb84ee4057b7f7999485be6ed85465",
               "ncbi/MedCPT-Query-Encoder", "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc", 512, "cls"),
}
stemmer = Stemmer.Stemmer("english")


def tokens(text):
    return stemmer.stemWords([t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP])


class BM25:
    """Exact BM25 over the whole corpus that stores counts only for words used in the topics."""

    def __init__(self, queries, docs):
        self.queries = {q: sorted(set(tokens(t))) for q, t in queries.items()}
        self.column = {w: j for j, w in enumerate(sorted({w for ws in self.queries.values() for w in ws}))}
        self.ids, tf, length = [], [], []
        for doc_id, title, text in docs:
            row, n = self.count(f"{title} {text}")
            self.ids.append(doc_id)
            tf.append(row)
            length.append(n)
        self.tf, self.length = np.vstack(tf), np.array(length)
        self.position = {d: i for i, d in enumerate(self.ids)}
        df = (self.tf > 0).sum(0)
        self.idf = np.log(1 + (len(self.ids) - df + 0.5) / (df + 0.5))
        self.mean_length = self.length.mean()

    def count(self, text):
        words = tokens(text)
        row = np.zeros(len(self.column), np.uint16)
        for w, c in Counter(w for w in words if w in self.column).items():
            row[self.column[w]] = c
        return row, len(words)

    def score(self, qid, tf, length):
        cols = [self.column[w] for w in self.queries[qid]]
        tf = np.atleast_2d(tf)[:, cols].astype(float)
        norm = K1 * (1 - B + B * np.atleast_1d(length) / self.mean_length)
        return (self.idf[cols] * tf / (tf + norm[:, None])).sum(1)

    def score_all(self, qid):
        return self.score(qid, self.tf, self.length)

    def score_text(self, qid, title, text):
        return float(self.score(qid, *self.count(f"{title} {text}"))[0])


def encode(name, side, items, batch=16):
    """Embed texts (queries) or (title, abstract) pairs. Finished chunks are cached by content."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    article, article_rev, query, query_rev, limit, pooling = ENCODERS[name]
    model_id, rev = (article, article_rev) if side == "article" else (query, query_rev)
    limit = limit if side == "article" else 64
    path = DATA / f"emb_{name}_{side}_{limit}.npz"
    cache = {}
    if path.exists():
        with np.load(path) as z:
            cache = dict(zip(z["keys"].tolist(), z["vectors"]))
    keys = [hashlib.sha1(json.dumps(x).encode()).hexdigest() for x in items]
    todo = sorted({k: x for k, x in zip(keys, items) if k not in cache}.items(), key=lambda kx: len(str(kx[1])))
    if todo:
        torch.set_num_threads(THREADS)
        tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=DATA / "models")
        model = AutoModel.from_pretrained(model_id, revision=rev, cache_dir=DATA / "models").eval()
        start = time.time()
        for i in range(0, len(todo), batch):
            part = [x for _, x in todo[i:i + batch]]
            if side == "article" and pooling == "cls":  # MedCPT was trained on title/abstract pairs
                enc = tok([t for t, _ in part], [a for _, a in part], truncation=True, padding=True,
                          max_length=limit, return_tensors="pt")
            else:
                enc = tok([" ".join(x) if side == "article" else x for x in part], truncation=True, padding=True,
                          max_length=limit, return_tensors="pt")
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
            if pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = enc["attention_mask"][..., None]
                vec = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
            cache.update(zip([k for k, _ in todo[i:i + batch]], vec.numpy().copy()))
            done = min(i + batch, len(todo))
            if (i // batch) % 60 == 59 or done == len(todo):
                np.savez(path, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
                print(f"{name} {side}: {done}/{len(todo)} in {time.time() - start:.0f}s", flush=True)
        del model
        gc.collect()
    return np.stack([cache[k] for k in keys])


def load_qrels():
    qrels = defaultdict(dict)
    with open(DATA / "treccovid_qrels.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qrels[r["query-id"]][r["corpus-id"]] = int(r["score"])
    return qrels


def pick_controls(doc, candidates, year, length):
    """Same year and at most 1.5 times longer or shorter; keep the nearest in length."""
    if year.get(doc) is None:
        return []
    gap = {c: abs(math.log(length[c] / length[doc])) for c in candidates if year.get(c) == year[doc]}
    near = [c for c in gap if gap[c] <= math.log(MAX_LENGTH_RATIO)]
    return sorted(near, key=lambda c: (gap[c], c))[:MAX_CONTROLS]


def run(limit=None):
    corpus = DATA / "treccovid_corpus.parquet"
    queries = dict(parquet_rows(DATA / "treccovid_queries.parquet", ["_id", "text"]))
    qrels = load_qrels()
    with open(RESULTS / "retracted_exact.csv", encoding="utf-8") as f:
        record = {r["doc_id"]: r for r in csv.DictReader(f) if r["benchmark"] == "TREC-COVID"}
    with open(RESULTS / "matches_to_check.csv", encoding="utf-8") as f:
        uncertain = {r["doc_id"] for r in csv.DictReader(f)}
    year = {d: min(info[2]) for d, info in cord19_info().items() if info[2]}

    bm25 = BM25(queries, parquet_rows(corpus, ["_id", "title", "text"]))
    print("BM25 index ready", len(bm25.ids), flush=True)
    length = {d: int(n) + 1 for d, n in zip(bm25.ids, bm25.length)}
    full_bm25, top = {}, {}
    for q in queries:
        s = bm25.score_all(q)
        order = np.lexsort((np.arange(len(s)), -s))[:DEPTH]
        top[q] = [bm25.ids[i] for i in order]
        full_bm25[q] = s

    # Every judged (topic, retracted paper) pair with its matched controls.
    pairs, dropped = [], 0
    for q, grades in qrels.items():
        for d in sorted(grades.keys() & record.keys()):
            same_grade = [c for c, g in grades.items() if g == grades[d] and c not in record and c not in uncertain
                          and c in length]
            controls = pick_controls(d, same_grade, year, length)
            if controls:
                pairs.append({"topic": q, "doc_id": d, "paper": record[d]["rw_record_id"], "grade": grades[d],
                              "controls": controls})
            else:
                dropped += 1
    pool = {q: set(top[q]) for q in queries}
    for p in pairs:
        pool[p["topic"]].update([p["doc_id"], *p["controls"]])
    needed = sorted(set().union(record, *pool.values()))
    print(f"{len(pairs)} pairs, {dropped} without a control, {len(needed)} documents to encode", flush=True)

    wanted = set(needed)
    text = {i: (t or "", a or "") for i, t, a in parquet_rows(corpus, ["_id", "title", "text"]) if i in wanted}
    if limit:
        for name in ENCODERS:
            encode(name, "article", [text[d] for d in needed[::max(1, len(needed) // limit)]])
        return
    tested = sorted({p["doc_id"] for p in pairs})
    variants = {(d, v): (prefix + strip_marker(text[d][0]), text[d][1])
                for d in tested for v, prefix in PREFIXES.items()}

    score = {"BM25": {q: {d: float(full_bm25[q][bm25.position[d]]) for d in pool[q] | record.keys()}
                      for q in queries}}
    variant_score = {"BM25": {(q, d, v): bm25.score_text(q, *variants[d, v])
                              for q, d in ((p["topic"], p["doc_id"]) for p in pairs) for v in PREFIXES}}
    del full_bm25
    for name in ENCODERS:
        qv = dict(zip(queries, encode(name, "query", list(queries.values()))))
        dv = dict(zip(needed, encode(name, "article", [text[d] for d in needed])))
        vv = dict(zip(variants, encode(name, "article", list(variants.values()))))
        score[name] = {q: {d: float(qv[q] @ dv[d]) for d in pool[q] | record.keys()} for q in queries}
        variant_score[name] = {(p["topic"], p["doc_id"], v): float(qv[p["topic"]] @ vv[p["doc_id"], v])
                               for p in pairs for v in PREFIXES}

    raw, out = [], {"pairs": len(pairs), "pairs_dropped": dropped, "topics": len({p["topic"] for p in pairs}),
                    "papers": len({p["paper"] for p in pairs}), "documents": len(tested),
                    "pairs_by_grade": dict(sorted(Counter(p["grade"] for p in pairs).items())),
                    "median_controls": float(np.median([len(p["controls"]) for p in pairs])),
                    "documents_encoded": len(needed), "matched": {}, "prefix": {}, "rerank": {}, "rerank_with_all_retracted": {}}
    for name in score:
        for p in pairs:
            q, d = p["topic"], p["doc_id"]
            s = score[name][q]
            others = np.array([s[x] for x in pool[q] if x != d])
            everyone = np.array([s[x] for x in pool[q]])  # each control ties with itself here, hence the -0.5 below
            controls = np.array([s[c] for c in p["controls"]])
            ranks = {v: rank_in(variant_score[name][q, d, v], others) for v in PREFIXES}
            raw.append({"system": name, "topic": q, "doc_id": d, "rw_record_id": p["paper"], "grade": p["grade"],
                        "controls": len(controls), "pool_size": len(others) + 1,
                        "win_rate": win_rate(s[d], controls), "rank": rank_in(s[d], others),
                        "median_control_rank": float(np.median([rank_in(x, everyone) - 0.5 for x in controls])),
                        **{f"rank_{v}": r for v, r in ranks.items()}})
        rows = [r for r in raw if r["system"] == name]
        topics, papers = [r["topic"] for r in rows], [r["rw_record_id"] for r in rows]
        win = [r["win_rate"] for r in rows]
        gap = [r["rank"] - r["median_control_rank"] for r in rows]
        relevant = [i for i, r in enumerate(rows) if r["grade"] > 0]
        strict = [i for i, r in enumerate(rows) if record[r["doc_id"]]["marked_in_text"] == "False"
                  and record[r["doc_id"]]["administrative"] == "False"]
        out["matched"][name] = {
            "win_rate_by_topic": cluster_bootstrap(win, topics), "win_rate_by_paper": cluster_bootstrap(win, papers),
            "win_rate_relevant_only": cluster_bootstrap([win[i] for i in relevant], [topics[i] for i in relevant]),
            "win_rate_strict": cluster_bootstrap([win[i] for i in strict], [topics[i] for i in strict]),
            "strict_pairs": len(strict), "median_rank_gap": cluster_bootstrap(gap, topics, np.median)}
        out["prefix"][name] = {}
        for v in ("retracted", "placebo"):
            change = [r[f"rank_{v}"] - r["rank_clean"] for r in rows]
            out["prefix"][name][v] = {
                "median_rank_change": cluster_bootstrap(change, topics, np.median),
                "mean_rank_change": cluster_bootstrap(change, topics),
                "moved_down": sum(c > 0 for c in change), "moved_up": sum(c < 0 for c in change)}
        extra = [r["rank_retracted"] - r["rank_placebo"] for r in rows]
        out["prefix"][name]["retracted_minus_placebo_mean"] = {
            "by_topic": cluster_bootstrap(extra, topics), "by_paper": cluster_bootstrap(extra, papers)}

    affected = [q for q in queries if any(qrels[q].get(d, 0) > 0 for d in record)]
    unmarked = {d for d in record if record[d]["marked_in_text"] == "False"}
    # Few retracted papers reach the BM25 candidates. Adding all of them to every topic bounds what a full-corpus
    # search could show: more documents in the list can only push a retracted paper further down.
    wide = {q: sorted({*top[q], *record}) for q in queries}
    for label, candidates in (("rerank", top), ("rerank_with_all_retracted", wide)):
        before, after = {}, {}
        for name in score:
            runs = {q: sorted(candidates[q], key=lambda d: (-score[name][q][d], d)) for q in queries}
            before[name] = np.array([ndcg_at_k(runs[q], qrels[q]) for q in queries])
            after[name] = np.array([ndcg_at_k(runs[q], {d: 0 if d in record else g for d, g in qrels[q].items()})
                                    for q in queries])
            change = after[name] - before[name]
            out[label][name] = {
                "ndcg_before": float(before[name].mean()), "ndcg_after": float(after[name].mean()),
                "ndcg_change": cluster_bootstrap(change, list(queries)), "largest_topic_drop": float(change.min()),
                "topics_with_retracted_in_top_10": sum(bool(record.keys() & set(runs[q][:10])) for q in queries),
                "topics_with_unmarked_retracted_in_top_10": sum(bool(unmarked & set(runs[q][:10])) for q in queries)}
        if label == "rerank":
            standard = before
        else:  # the added papers are mostly unjudged, so the metric counts them as not relevant
            for name in score:
                out[label][name]["ndcg_change_from_adding"] = cluster_bootstrap(before[name] - standard[name], list(queries))
        for when, value in (("before", before), ("after", after)):
            out[label][f"system_order_{when}"] = sorted(score, key=lambda n: -value[n].mean())
    out["retracted_in_bm25_top_50"] = sum(d in record for q in queries for d in top[q])
    out["affected_topics"] = len(affected)
    out["relevant_pairs_retracted"] = sum(qrels[q].get(d, 0) > 0 for q in queries for d in record)
    out["judged_pairs_retracted"] = sum(d in qrels[q] for q in queries for d in record)

    with open(RESULTS / "matched_pairs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, raw[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in raw)
    (RESULTS / "ranking.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, help="only encode about this many documents, to time the encoders")
    run(parser.parse_args().pilot)

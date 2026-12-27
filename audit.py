"""Join each benchmark to the Retraction Watch list and write the audited identifiers."""
import csv
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import requests

from download import DATA
from matching import is_marked, load_retractions, norm_doi, norm_pmid, title_similarity

RESULTS = Path(__file__).parent / "results"
# Corpus release for TREC-COVID; first publication of the dataset paper for the others.
FROZEN = {"TREC-COVID": date(2020, 7, 16), "SciFact": date(2020, 4, 30), "NFCorpus": date(2016, 3, 9),
          "PubMedQA labeled": date(2019, 9, 13), "PubMedQA unlabeled": date(2019, 9, 13),
          "PubMedQA artificial": date(2019, 9, 13)}
FIELDS = ["benchmark", "doc_id", "match", "doc_doi", "doc_pmid", "rw_record_id", "rw_doi", "rw_pmid",
          "retraction_date", "retracted_before_freeze", "marked_in_text", "administrative",
          "title_similarity", "pubmed_flags_retraction"]


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(1000, columns=columns):
        yield from zip(*(batch[c].to_pylist() for c in columns))


def cord19_info():
    """cord_uid -> DOIs, PMIDs and years. One cord_uid can span several metadata rows."""
    info = defaultdict(lambda: (set(), set(), set()))
    with open(DATA / "cord19_metadata.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            dois, pmids, years = info[r["cord_uid"]]
            if doi := norm_doi(r["doi"]):
                dois.add(doi)
            if pmid := norm_pmid(r["pubmed_id"]):
                pmids.add(pmid)
            if r["publish_time"][:4].isdigit():
                years.add(int(r["publish_time"][:4]))
    return info


def nfcorpus_pmids():
    """MED-id -> PMID, from the PubMed links in the original release. The archive is read, never unpacked."""
    with tarfile.open(DATA / "nfcorpus.tar.gz") as tar:
        lines = tar.extractfile("nfcorpus/raw/doc_dump.txt").read().decode("utf-8").strip().split("\n")
    found = {}
    for line in lines:
        doc_id, url = line.split("\t")[:2]
        if m := re.search(r"/pubmed/(\d+)", url):
            found[doc_id] = [m.group(1)]
    return found


def documents(cord):
    """Yield (benchmark, id, title, text, dois, pmids) one document at a time."""
    for i, title, text in parquet_rows(DATA / "treccovid_corpus.parquet", ["_id", "title", "text"]):
        dois, pmids, _ = cord.get(i, ((), (), ()))
        yield "TREC-COVID", i, title, text, dois, pmids
    ids = json.loads((DATA / "scifact_ids.json").read_text())
    for i, title, text in parquet_rows(DATA / "scifact_corpus.parquet", ["_id", "title", "text"]):
        x = ids[i]
        yield "SciFact", i, title, text, filter(None, [norm_doi(x["doi"])]), filter(None, [norm_pmid(x["pmid"])])
    links = nfcorpus_pmids()
    for i, title, text in parquet_rows(DATA / "nfcorpus_corpus.parquet", ["_id", "title", "text"]):
        yield "NFCorpus", i, title, text, (), links.get(i, ())
    for split in ("labeled", "unlabeled", "artificial"):
        for i, title in parquet_rows(DATA / f"pubmedqa_{split}.parquet", ["pubid", "question"]):
            yield f"PubMedQA {split}", str(i), title, "", (), [str(i)]


def pubmed_flags(pmids):
    """Ask PubMed itself whether each PMID carries the type 'Retracted Publication'."""
    path = DATA / "pubmed_flags.json"
    flags = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted(set(pmids) - flags.keys())
    for i in range(0, len(todo), 150):
        r = requests.post("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", timeout=60,
                          data={"db": "pubmed", "retmode": "json", "id": ",".join(todo[i:i + 150])})
        r.raise_for_status()
        result = r.json()["result"]
        for p in todo[i:i + 150]:
            types = result.get(p, {}).get("pubtype")
            flags[p] = None if types is None else "Retracted Publication" in types
        time.sleep(1)
    path.write_text(json.dumps(flags))
    return flags


def run():
    RESULTS.mkdir(exist_ok=True)
    index = load_retractions(DATA / "retraction_watch.csv")
    totals, with_id, notices, rows = Counter(), Counter(), Counter(), []
    for bench, i, title, text, dois, pmids in documents(cord19_info()):
        dois, pmids = sorted(dois), sorted(pmids)
        totals[bench] += 1
        with_id[bench] += bool(dois or pmids)
        kind, rec = index.match(dois, pmids, title)
        if kind == "notice":
            notices[bench] += 1
        elif kind:
            rows.append({
                "benchmark": bench, "doc_id": i, "match": kind, "doc_doi": ";".join(dois), "doc_pmid": ";".join(pmids),
                "rw_record_id": rec["id"], "rw_doi": rec["doi"] or "", "rw_pmid": rec["pmid"] or "",
                "retraction_date": rec["date"], "retracted_before_freeze": bool(rec["date"] and rec["date"] <= FROZEN[bench]),
                "marked_in_text": is_marked(title, text), "administrative": rec["administrative"],
                "title_similarity": round(title_similarity(title, rec["title"]), 3)})
    flags = pubmed_flags([p for r in rows if r["match"] != "title" for p in r["doc_pmid"].split(";") if p])
    for r in rows:
        seen = [flags.get(p) for p in r["doc_pmid"].split(";")] if r["match"] != "title" else []
        r["pubmed_flags_retraction"] = True if True in seen else False if False in seen else ""

    exact = [r for r in rows if r["match"] in ("doi", "pmid")]
    to_check = [r for r in rows if r["match"] in ("title", "conflict")]
    for name, part, extra in (("retracted_exact.csv", exact, []),
                              ("matches_to_check.csv", to_check, ["same_paper_yes_no", "checked_by"])):
        with open(RESULTS / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, FIELDS + extra, restval="", lineterminator="\n")
            w.writeheader()
            w.writerows(part)

    table = {}
    for bench in totals:
        e = [r for r in exact if r["benchmark"] == bench]
        table[bench] = {
            "documents": totals[bench], "with_doi_or_pmid": with_id[bench], "retracted_exact": len(e),
            "per_1000": round(1000 * len(e) / totals[bench], 2),
            "unmarked": sum(not r["marked_in_text"] for r in e),
            "retracted_before_freeze": sum(r["retracted_before_freeze"] for r in e),
            "unmarked_and_retracted_before_freeze": sum(r["retracted_before_freeze"] and not r["marked_in_text"] for r in e),
            "administrative_reason": sum(r["administrative"] for r in e),
            "pubmed_agrees": sum(r["pubmed_flags_retraction"] is True for r in e),
            "pubmed_disagrees": sum(r["pubmed_flags_retraction"] is False for r in e),
            "title_only_unchecked": sum(r["benchmark"] == bench and r["match"] == "title" for r in to_check),
            "title_conflict_unchecked": sum(r["benchmark"] == bench and r["match"] == "conflict" for r in to_check),
            "retraction_notices": notices[bench]}
        print(bench, table[bench], flush=True)
    (RESULTS / "prevalence.json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    run()

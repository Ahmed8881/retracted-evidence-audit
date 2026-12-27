"""Fetch the pinned source files into data/. Nothing here is redistributed in the repo."""
import json
import time
import zipfile
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
import requests

DATA = Path(__file__).parent / "data"
HF = "https://huggingface.co/datasets/{}/resolve/{}/{}"
RW_COMMIT = "fd02de51641b7a45082217e496bbc7122b53c9c9"  # Retraction Watch release of 2026-12-24
PQA_COMMIT = "9001f2853fb87cab8d220904e0de81ac6973b318"

FILES = {
    "retraction_watch.csv": f"https://gitlab.com/crossref/retraction-watch-data/-/raw/{RW_COMMIT}/retraction_watch.csv",
    # The CORD-19 release behind TREC-COVID round 5; it holds the DOI and PMID of each cord_uid.
    "cord19_metadata.csv": "https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2020-07-16/metadata.csv",
    "treccovid_corpus.parquet": HF.format("BeIR/trec-covid", "7e16fde3016c639c7f856e803f4bab92645562c4", "corpus/corpus-00000-of-00001.parquet"),
    "treccovid_queries.parquet": HF.format("BeIR/trec-covid", "7e16fde3016c639c7f856e803f4bab92645562c4", "queries/queries-00000-of-00001.parquet"),
    "treccovid_qrels.tsv": HF.format("BeIR/trec-covid-qrels", "532ac68ee6756ac22c9346eebf65bd3c6a042e10", "test.tsv"),
    "scifact_corpus.parquet": HF.format("BeIR/scifact", "b3b5335604bf5ee3c4447671af975ea25143d4f5", "corpus/corpus-00000-of-00001.parquet"),
    # The zip, unlike the parquet copy, keeps the PubMed link of each document.
    "nfcorpus.zip": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
}


def fetch(name, url):
    path = DATA / name
    if path.exists():
        return
    part = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(path)
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


def fetch_pubmedqa_ids():
    """Read only the id and title columns over HTTP, which avoids 300 MB of abstracts."""
    for split in ("labeled", "unlabeled", "artificial"):
        path = DATA / f"pubmedqa_{split}.parquet"
        if path.exists():
            continue
        url = HF.format("qiaojin/PubMedQA", PQA_COMMIT, f"pqa_{split}/train-00000-of-00001.parquet")
        with fsspec.open(url, "rb") as f:
            table = pq.read_table(f, columns=["pubid", "question"])
        pq.write_table(table, path)
        print(f"{path.name}: {table.num_rows} rows", flush=True)


def fetch_scifact_ids():
    """SciFact ids are Semantic Scholar corpus ids; ask its public API for the DOI and PMID."""
    path = DATA / "scifact_ids.json"
    if path.exists():
        return
    ids = pq.read_table(DATA / "scifact_corpus.parquet", columns=["_id"])["_id"].to_pylist()
    found = {}
    for i in range(0, len(ids), 500):
        batch = ids[i:i + 500]
        for attempt in range(40):
            r = requests.post("https://api.semanticscholar.org/graph/v1/paper/batch",
                              params={"fields": "externalIds"}, timeout=60,
                              json={"ids": [f"CorpusId:{x}" for x in batch]})
            if r.status_code == 200:
                break
            time.sleep(min(5 * (attempt + 1), 60))  # the keyless tier is shared and often says 429
        r.raise_for_status()
        for doc_id, paper in zip(batch, r.json(), strict=True):
            ext = (paper or {}).get("externalIds") or {}
            found[doc_id] = {"doi": ext.get("DOI"), "pmid": ext.get("PubMed")}
        print(f"scifact ids {len(found)}/{len(ids)}", flush=True)
        time.sleep(3)
    path.write_text(json.dumps(found))


def main():
    DATA.mkdir(exist_ok=True)
    for name, url in FILES.items():
        fetch(name, url)
    with zipfile.ZipFile(DATA / "nfcorpus.zip") as z:
        (DATA / "nfcorpus.jsonl").write_bytes(z.read("nfcorpus/corpus.jsonl"))
    fetch_pubmedqa_ids()
    fetch_scifact_ids()


if __name__ == "__main__":
    main()

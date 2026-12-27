"""Decide whether a benchmark document is a paper listed as retracted."""
import csv
import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher

MARKER = re.compile(
    r"^\W*(?:retracted|withdrawn|removed)(?:\s+(?:article|paper))?\s*[:.\]\-–—]+\s*"
    r"|^\W*(?:retraction|withdrawal|removal)(?:\s+(?:notice|note))?(?:\s+(?:to|for|of))?\s*[:\]–—]+\s*"
    r"|\s*[\[(](?:retracted|withdrawn)(?:\s+(?:article|paper))?[\])]\W*$",
    re.I)
TEXT_MARKER = re.compile(
    r"(?:article|paper|study|publication|manuscript|preprint) (?:has|was|is) (?:\w+ ){0,2}(?:retracted|withdrawn)"
    r"|authors have withdrawn (?:this|their)|withdraw this (?:article|paper|manuscript|preprint)", re.I)
# Reasons that do not by themselves question the findings.
ADMINISTRATIVE = {"Duplication of Content through Error by Journal/Publisher", "Withdrawn as Out of Date",
                  "Retract and Replace"}
MIN_TITLE_WORDS = 5  # shorter titles such as "Covid-19" match unrelated papers


def norm_doi(value):
    m = re.search(r"10\.\d{4,9}/\S+", str(value or "").lower())
    return m.group(0).rstrip(".,;") if m else None


def norm_pmid(value):
    value = str(value or "").strip()
    return value.lstrip("0") if value.isdigit() and int(value) else None


def strip_marker(title):
    return MARKER.sub("", title or "").strip()


def norm_title(title):
    text = unicodedata.normalize("NFKD", strip_marker(title)).lower()
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def is_marked(title, text=""):
    """True if a reader of the benchmark text could see that the paper was retracted."""
    return bool(MARKER.search(title or "") or TEXT_MARKER.search((text or "")[:400]))


def title_similarity(a, b):
    return SequenceMatcher(None, norm_title(a), norm_title(b), autojunk=False).ratio()


def parse_date(value):
    return datetime.strptime(value.split()[0], "%m/%d/%Y").date() if value and value.strip() else None


def titles_conflict(a, b):
    """True if two titles look like different papers. A missing subtitle is not a conflict."""
    a, b = norm_title(a), norm_title(b)
    return title_similarity(a, b) < 0.8 and not (a and b and (a.startswith(b) or b.startswith(a)))


class RetractionIndex:
    """Lookup of standing retractions by DOI, PMID and normalised title."""

    def __init__(self, rows):
        rows = list(rows)
        reinstated = {}
        for r in rows:
            if r["nature"] == "Reinstatement":
                for key in (r["doi"], r["pmid"]):
                    if key and r["date"]:
                        reinstated[key] = max(r["date"], reinstated.get(key, r["date"]))
        self.by_doi, self.by_pmid, self.by_title, self.notices = {}, {}, {}, set()
        for r in sorted((r for r in rows if r["nature"] == "Retraction"),
                        key=lambda r: (r["date"] is None, r["date"], int(r["id"]))):
            back = max((reinstated[k] for k in (r["doi"], r["pmid"]) if k in reinstated), default=None)
            if back and r["date"] and back >= r["date"]:
                continue
            # setdefault keeps the earliest retraction when a paper is listed twice
            if r["doi"]:
                self.by_doi.setdefault(r["doi"], r)
            if r["pmid"]:
                self.by_pmid.setdefault(r["pmid"], r)
            if len(r["title"].split()) >= MIN_TITLE_WORDS:
                self.by_title.setdefault(r["title"], r)
            self.notices.update(k for k in (r["notice_doi"], r["notice_pmid"]) if k)
        self.notices -= self.by_doi.keys() | self.by_pmid.keys()

    def match(self, dois=(), pmids=(), title=""):
        """Return (kind, record); kind is doi, pmid, conflict, notice, title or None. Identifiers win over titles.

        conflict: the identifier matches but the titles do not, e.g. one DOI for a whole abstract book.
        """
        for kind, keys, table in (("doi", dois, self.by_doi), ("pmid", pmids, self.by_pmid)):
            for key in keys:
                if key in table:
                    return "conflict" if titles_conflict(title, table[key]["title"]) else kind, table[key]
        if self.notices.intersection(dois) or self.notices.intersection(pmids):
            return "notice", None
        record = self.by_title.get(norm_title(title))
        return ("title", record) if record else (None, None)


def load_retractions(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return RetractionIndex({
            "id": r["Record ID"], "nature": r["RetractionNature"], "title": norm_title(r["Title"]),
            "doi": norm_doi(r["OriginalPaperDOI"]), "pmid": norm_pmid(r["OriginalPaperPubMedID"]),
            "notice_doi": norm_doi(r["RetractionDOI"]), "notice_pmid": norm_pmid(r["RetractionPubMedID"]),
            "date": parse_date(r["RetractionDate"]), "administrative": bool(ADMINISTRATIVE.intersection(r["Reason"].split(";"))),
        } for r in csv.DictReader(f))

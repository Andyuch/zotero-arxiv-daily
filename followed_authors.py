"""Conservative, deterministic author matching for the daily digest.

Names are matched as whole normalized strings, never as substrings or initials.
Ambiguous names require the matching author's own ORCID or affiliation.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

CATALOG = Path(__file__).with_name("followed_authors.json")


def normalize_name(value):
    return "".join(c for c in unicodedata.normalize("NFKD", str(value or "")).casefold()
                   if c.isalnum())


def _normalize_words(value):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize(
        "NFKD", str(value or "")).casefold()))


def normalize_orcid(value):
    return str(value or "").rstrip("/").rsplit("/", 1)[-1].upper()


def load_followed(path=CATALOG):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("followed_authors.json must be a list")
    names = set()
    for spec in data:
        name = spec["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Invalid or duplicate followed author")
        names.add(name)
        if spec.get("orcid") and not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", spec["orcid"]):
            raise ValueError("Invalid ORCID for " + name)
        if spec.get("require_identity") and not (spec.get("orcid") or spec.get("affiliations")):
            raise ValueError("Identity evidence required for " + name)
    return data


def author_matches(author, spec):
    actual_id = normalize_orcid(author.get("orcid"))
    expected_id = normalize_orcid(spec.get("orcid"))
    if actual_id and expected_id:
        # An explicit conflicting ID overrides even a matching name.
        return actual_id == expected_id
    names = [spec.get("search_name", spec["name"]), *spec.get("aliases", [])]
    if normalize_name(author.get("name")) not in {normalize_name(n) for n in names}:
        return False
    if not spec.get("require_identity"):
        return True
    for raw_affiliation in author.get("affiliations", []):
        affiliation = " " + _normalize_words(raw_affiliation) + " "
        for expected in spec.get("affiliations", []):
            needle = " " + _normalize_words(expected) + " "
            if needle not in affiliation:
                continue
            # Avoid Nanjing University of ... (a different institution).
            if expected == "Nanjing University" and " nanjing university of " in affiliation:
                continue
            return True
    return False


def annotate_followed(papers, catalog):
    for paper in papers:
        records = getattr(paper, "author_identities", None)
        if records is None:
            records = [{"name": getattr(a, "name", a)}
                       for a in getattr(paper, "authors", [])]
        hits = {spec["name"] for spec in catalog
                if any(author_matches(author, spec) for author in records)}
        paper.followed_authors = sorted(set(getattr(paper, "followed_authors", [])) | hits)


def new_followed(paper):
    return bool(getattr(paper, "followed_authors", []) and
                getattr(paper, "recommendation_status", "new") == "new")


def summary_text(status):
    if status is None:
        return ""
    checked, total = status["checked"], status["total"]
    found, shown = status["new_matches"], status["shown"]
    if found == 0:
        result = "No new matching work detected in available sources."
    else:
        result = f"{found} new matched paper(s); {shown} included in this digest."
    return (f"Following {total} researchers · Crossref author searches completed: {checked}/{total}. "
            + ("Coverage incomplete; " if checked < total else "") + result)

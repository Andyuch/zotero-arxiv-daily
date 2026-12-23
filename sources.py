from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import requests
from loguru import logger
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from paper import JournalPaper
from followed_authors import annotate_followed


CATALOG_PATH = Path(__file__).with_name("journal_sources.json")
CROSSREF_API = "https://api.crossref.org"
ARXIV_CLOCK_TZ = ZoneInfo("America/New_York")
ARXIV_ANNOUNCEMENT_HOUR = 20
CROSSREF_BOUNDARY_OVERLAP_HOURS = 2


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    value = re.sub(r"<[^>]+>", " ", str(value))
    return " ".join(value.split())


def _crossref_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": user_agent})
    return session


def load_journal_catalog(groups: str | Iterable[str]) -> list[dict]:
    """Load selected journal groups plus optional EXTRA_JOURNALS_JSON entries."""
    if isinstance(groups, str):
        selected = [g.strip().lower() for g in groups.split(",") if g.strip()]
    else:
        selected = [str(g).strip().lower() for g in groups if str(g).strip()]

    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        catalog = json.load(f)

    journals: list[dict] = []
    for group in selected:
        if group not in catalog:
            logger.warning("Unknown journal group '{}'; skipping.", group)
            continue
        for item in catalog[group]:
            journals.append({"group": group, "journal": item["journal"], "issn": item["issn"]})

    extra = os.environ.get("EXTRA_JOURNALS_JSON", "").strip()
    if extra:
        try:
            parsed = json.loads(extra)
            if not isinstance(parsed, list):
                raise ValueError("EXTRA_JOURNALS_JSON must be a JSON list")
            for item in parsed:
                journals.append({
                    "group": str(item.get("group", "extra")),
                    "journal": str(item["journal"]),
                    "issn": str(item["issn"]),
                })
        except Exception as exc:
            logger.warning("Ignoring invalid EXTRA_JOURNALS_JSON: {}", exc)

    seen: set[str] = set()
    unique: list[dict] = []
    for item in journals:
        issn = item["issn"].upper()
        if issn in seen:
            continue
        seen.add(issn)
        unique.append(item)
    return unique


def _date_parts(item: dict) -> str | None:
    for key in ("published-online", "published-print", "published", "issued"):
        parts = item.get(key, {}).get("date-parts")
        if parts and parts[0]:
            values = list(parts[0])
            while len(values) < 3:
                values.append(1)
            try:
                return f"{int(values[0]):04d}-{int(values[1]):02d}-{int(values[2]):02d}"
            except (TypeError, ValueError):
                pass
    return None


def _authors_and_affiliations(item: dict) -> tuple[list[str], list[str]]:
    authors: list[str] = []
    affiliations: list[str] = []
    for author in item.get("author", []) or []:
        given = _clean_text(author.get("given"))
        family = _clean_text(author.get("family"))
        name = " ".join(x for x in (given, family) if x).strip()
        if name:
            authors.append(name)
        for affiliation in author.get("affiliation", []) or []:
            aff_name = _clean_text(affiliation.get("name"))
            if aff_name and aff_name not in affiliations:
                affiliations.append(aff_name)
    return authors, affiliations


def _best_pdf_url(item: dict) -> str | None:
    for link in item.get("link", []) or []:
        content_type = str(link.get("content-type", "")).lower()
        url = link.get("URL")
        if url and "pdf" in content_type:
            return url
    return None


def _paper_from_crossref(item: dict, configured_journal: str) -> JournalPaper | None:
    titles = item.get("title") or []
    title = _clean_text(titles[0] if titles else "")
    if not title:
        return None

    container = item.get("container-title") or []
    journal = _clean_text(container[0] if container else configured_journal) or configured_journal
    doi = _clean_text(item.get("DOI")) or None
    article_url = _clean_text(item.get("URL")) or (f"https://doi.org/{doi}" if doi else "")
    abstract = _clean_text(item.get("abstract"))
    authors, affiliations = _authors_and_affiliations(item)

    paper = JournalPaper(
        title=title,
        summary=abstract,
        authors=authors,
        journal=journal,
        source="Crossref",
        doi=doi,
        paper_url=article_url,
        pdf_url=_best_pdf_url(item),
        affiliations=affiliations,
        published_at=_date_parts(item),
    )
    paper.author_identities = [
        {
            "name": " ".join(filter(None, (_clean_text(author.get("given")), _clean_text(author.get("family"))))),
            "orcid": author.get("ORCID"),
            "affiliations": [_clean_text(aff.get("name")) for aff in author.get("affiliation", []) or []],
        }
        for author in item.get("author", []) or []
    ]
    paper.crossref_created_at = _clean_text(
        (item.get("created") or {}).get("date-time")
    ) or None
    return paper


def latest_completed_arxiv_clock_window(
    now: datetime | None = None,
) -> tuple[datetime, datetime]:
    """Return the most recent completed 20:00 ET -> 20:00 ET literature day.

    The arXiv daily feed changes on the arXiv announcement clock rather than at
    UTC midnight. Anchoring Crossref to the same clock keeps a morning digest
    stable: rerunning it later in the same arXiv day queries the exact same
    Crossref interval instead of an incomplete moving calendar day.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    current_et = current.astimezone(ARXIV_CLOCK_TZ)
    end_et = current_et.replace(
        hour=ARXIV_ANNOUNCEMENT_HOUR,
        minute=0,
        second=0,
        microsecond=0,
    )
    if current_et < end_et:
        end_et -= timedelta(days=1)

    start_et = end_et - timedelta(days=1)
    return start_et.astimezone(timezone.utc), end_et.astimezone(timezone.utc)


def _crossref_timestamp(value: datetime) -> str:
    """Crossref accepts ISO timestamps to second precision; send them in UTC."""
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def widened_crossref_window(
    now: datetime | None = None,
    overlap_hours: int = CROSSREF_BOUNDARY_OVERLAP_HOURS,
) -> tuple[datetime, datetime]:
    """Widen the completed arXiv-clock day by a small boundary overlap.

    Consecutive daily queries overlap only around the 20:00 ET boundary:
    18:00 ET -> 22:00 ET for the default ±2 h margin. Persistent ingestion
    history removes those overlap records before they enter ranking.
    """
    if overlap_hours < 0:
        raise ValueError("overlap_hours must be nonnegative")
    start, end = latest_completed_arxiv_clock_window(now)
    margin = timedelta(hours=overlap_hours)
    return start - margin, end + margin


def fetch_crossref_papers(
    groups: str = "nature,science,acs,materials",
    rows_per_journal: int = 100,
    mailto: str | None = None,
    *,
    now: datetime | None = None,
    lookback_days: int | None = None,
) -> list[JournalPaper]:
    """Retrieve one completed arXiv-clock day with a ±2 h safety overlap.

    Crossref is filtered by created date (first metadata deposit), using the
    same 20:00 America/New_York boundary as arXiv. The default retrieval window
    is widened from 20:00→20:00 to 18:00→22:00 ET. A persistent ingestion ledger
    removes overlap records before ranking, so the safety margin does not make
    journal papers accumulate across days. lookback_days is retained only for
    backwards compatibility and no longer controls the window.
    """
    journals = load_journal_catalog(groups)
    if not journals:
        return []

    user_agent = "zotero-arxiv-daily/0.3.5 (https://github.com/Andyuch/zotero-arxiv-daily)"
    session = _crossref_session(user_agent)

    if lookback_days not in (None, 1):
        logger.warning(
            "CROSSREF_LOOKBACK_DAYS={} is deprecated and ignored; "
            "Crossref now follows one completed arXiv-clock day.",
            lookback_days,
        )

    logical_start, logical_end = latest_completed_arxiv_clock_window(now)
    start, end = widened_crossref_window(now)
    date_filter = (
        f"from-created-date:{_crossref_timestamp(start)},"
        f"until-created-date:{_crossref_timestamp(end)}"
    )
    logger.info(
        "Crossref logical day: {} -> {} UTC; retrieval overlap: {} -> {} UTC.",
        _crossref_timestamp(logical_start),
        _crossref_timestamp(logical_end),
        _crossref_timestamp(start),
        _crossref_timestamp(end),
    )

    papers: list[JournalPaper] = []
    for index, spec in enumerate(journals):
        params = {
            "filter": date_filter,
            "rows": max(1, min(int(rows_per_journal), 1000)),
            "sort": "created",
            "order": "desc",
        }
        if mailto:
            params["mailto"] = mailto

        url = f"{CROSSREF_API}/journals/{spec['issn']}/works"
        try:
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            message = response.json().get("message", {})
            items = message.get("items", [])
            if message.get("total-results", len(items)) > len(items):
                logger.warning(
                    "Crossref window for {} contains more records than the configured cap {}; "
                    "increase CROSSREF_ROWS_PER_JOURNAL if needed.",
                    spec["journal"], params["rows"],
                )
        except Exception as exc:
            logger.warning(
                "Crossref retrieval failed for {} ({}): {}",
                spec["journal"], spec["issn"], exc,
            )
            continue

        count = 0
        for item in items:
            if item.get("type") not in (None, "journal-article"):
                continue
            paper = _paper_from_crossref(item, spec["journal"])
            if paper is not None:
                papers.append(paper)
                count += 1

        logger.info("Crossref: {} new records from {} ({})", count, spec["journal"], spec["issn"])
        if index < len(journals) - 1:
            time.sleep(0.15)

    logger.info(
        "Crossref: built {} candidate records from {} configured journals.",
        len(papers), len(journals),
    )
    return papers


def fetch_followed_papers(catalog, mailto=None, *, now=None, budget_seconds=150):
    """Search the same deposit window across Crossref, independently of journals.

    Try every PI before retrying transient failures once. Share a single time
    budget between both passes; leave normal retrieval/delivery independent.
    """
    start, end = widened_crossref_window(now)
    date_filter = (f"from-created-date:{_crossref_timestamp(start)},"
                   f"until-created-date:{_crossref_timestamp(end)},type:journal-article")
    papers, checked = [], 0
    deadline = time.monotonic() + budget_seconds
    retry_pending = []
    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "zotero-arxiv-daily/0.3.5 (https://github.com/Andyuch/zotero-arxiv-daily)"
        })
        for attempt in (0, 1):
            batch = catalog if attempt == 0 else retry_pending
            if attempt == 1 and batch and deadline - time.monotonic() >= 3:
                time.sleep(1)
            for spec in batch:
                remaining = deadline - time.monotonic()
                if remaining < 2:
                    logger.warning("Author search time budget exhausted; continuing with partial coverage.")
                    return papers, checked
                # Split the remaining budget between connect and read. A slower
                # retry is permitted only after the first pass; no adapter retries.
                connect_timeout = min(3, remaining / 3)
                read_timeout = min(8 if attempt == 0 else 12, remaining - connect_timeout)
                params = {"filter": date_filter, "rows": 100}
                if spec.get("orcid"):
                    params["filter"] += ",orcid:" + spec["orcid"]
                else:
                    params["query.author"] = spec.get("search_name", spec["name"])
                if mailto:
                    params["mailto"] = mailto
                try:
                    response = session.get(f"{CROSSREF_API}/works", params=params,
                                           timeout=(connect_timeout, read_timeout))
                    if (response.status_code == 429 or
                            (response.status_code == 503 and response.headers.get("Retry-After"))):
                        logger.warning("Author search rate limited/unavailable with backoff; stopping optional lookup.")
                        return papers, checked
                    if response.status_code in (500, 502, 503, 504):
                        if attempt == 0:
                            retry_pending.append(spec)
                        logger.warning("Author search HTTP {} for {} (attempt {}).",
                                       response.status_code, spec["name"], attempt + 1)
                    else:
                        response.raise_for_status()
                        message = response.json()["message"]
                        items = message["items"]
                        if not isinstance(items, list):
                            raise ValueError("Invalid Crossref items")
                        matches = []
                        for item in items:
                            if item.get("type") != "journal-article":
                                continue
                            paper = _paper_from_crossref(item, "")
                            if paper:
                                matches.append(paper)
                        annotate_followed(matches, catalog)
                        papers.extend(p for p in matches if spec["name"] in p.followed_authors)
                        if message.get("total-results", len(items)) <= len(items):
                            checked += 1
                        else:
                            logger.warning("Author search result cap reached for {}.", spec["name"])
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                    if attempt == 0:
                        retry_pending.append(spec)
                    logger.warning("Author search failed for {} ({}, attempt {}).",
                                   spec["name"], type(exc).__name__, attempt + 1)
                except Exception as exc:
                    # Do not log request URLs (which may contain the contact email).
                    logger.warning("Author search failed for {} ({}).", spec["name"], type(exc).__name__)
                if deadline - time.monotonic() > 0.2:
                    time.sleep(0.2)
    return papers, checked


def _normalized_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _priority(paper) -> int:
    journal = str(getattr(paper, "journal", "") or "").strip().lower()
    doi = getattr(paper, "doi", None)
    if doi:
        return 3
    if journal and journal != "arxiv":
        return 2
    return 1


def deduplicate_papers(papers: list) -> list:
    """Deduplicate DOI/title collisions, preferring the journal version."""
    result: list = []
    title_to_index: dict[str, int] = {}
    doi_to_index: dict[str, int] = {}

    for paper in papers:
        title_key = _normalized_title(getattr(paper, "title", ""))
        doi = str(getattr(paper, "doi", "") or "").lower().strip()

        existing_index = None
        if doi and doi in doi_to_index:
            existing_index = doi_to_index[doi]
        elif title_key and title_key in title_to_index:
            existing_index = title_to_index[title_key]

        if existing_index is None:
            index = len(result)
            result.append(paper)
            if title_key:
                title_to_index[title_key] = index
            if doi:
                doi_to_index[doi] = index
            continue

        existing = result[existing_index]
        hits = sorted(set(getattr(existing, "followed_authors", [])) |
                      set(getattr(paper, "followed_authors", [])))
        if hits:
            existing.followed_authors = hits
            paper.followed_authors = hits
        if _priority(paper) > _priority(existing):
            old_title = _normalized_title(getattr(existing, "title", ""))
            old_doi = str(getattr(existing, "doi", "") or "").lower().strip()
            result[existing_index] = paper
            if old_title:
                title_to_index.pop(old_title, None)
            if old_doi:
                doi_to_index.pop(old_doi, None)
            if title_key:
                title_to_index[title_key] = existing_index
            if doi:
                doi_to_index[doi] = existing_index

    return result

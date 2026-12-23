"""Offline tests of author identity, optional retrieval and presentation."""
import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from followed_authors import annotate_followed, author_matches, load_followed, summary_text
from recommendation_history import paper_keys, select_recommendations
from site_builder import build_daily_payload, publish_daily_payload
import test_delivery_surfaces as surfaces
from test_delivery_surfaces import example_paper


CATALOG = load_followed()
WEI = next(s for s in CATALOG if s["name"].startswith("Wei Wang"))
DELOR = next(s for s in CATALOG if s["name"] == "Milan Delor")


class FollowedIdentityTests(unittest.TestCase):
    def test_catalog_contains_25_unique_researchers(self):
        self.assertEqual(len(CATALOG), 25)
        self.assertEqual(len({s["name"] for s in CATALOG}), 25)
        self.assertEqual(len({s["orcid"] for s in CATALOG}), 25)
        for spec in CATALOG:
            self.assertTrue(spec["identity_source"].startswith("https://"))
            self.assertRegex(spec["orcid"], r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
            digits = spec["orcid"].replace("-", "")
            n = 0
            for digit in digits[:-1]:
                n = (n + int(digit)) * 2
            self.assertEqual(digits[-1], "0123456789X"[(12 - n % 11) % 11])

    def test_verified_id_matches_even_when_name_abbreviated(self):
        self.assertTrue(author_matches({"name": "W. Wang", "orcid":
                        "https://orcid.org/0000-0002-4628-1755"}, WEI))

    def test_conflicting_orcid_rejected_even_with_affiliation(self):
        self.assertFalse(author_matches({"name": "Wei Wang", "orcid": "0000-0000-0000-0000",
                        "affiliations": ["Nanjing University"]}, WEI))

    def test_name_only_and_different_nanjing_university_rejected(self):
        for affiliation in ([], ["Nanjing University of Science and Technology"],
                            ["Nanjing University of Posts and Telecommunications"]):
            self.assertFalse(author_matches({"name": "Wei Wang", "affiliations": affiliation}, WEI))

    def test_correct_person_affiliation_matches(self):
        self.assertTrue(author_matches({"name": "Wei Wang", "affiliations":
                        ["School of Chemistry, Nanjing University, China"]}, WEI))

    def test_never_borrow_coauthor_affiliation(self):
        paper = SimpleNamespace(authors=[], affiliations=["Nanjing University"],
              author_identities=[{"name": "Wei Wang", "affiliations": ["Tsinghua University"]},
                                 {"name": "Different Author", "affiliations": ["Nanjing University"]}])
        annotate_followed([paper], [WEI])
        self.assertEqual(paper.followed_authors, [])

    def test_exact_name_alias_and_unicode_normalization(self):
        for name, labels in (("Naomi Ginsberg", ["Naomi S. Ginsberg"]),
                             ("Frederic Kanoufi", ["Frédéric Kanoufi"]),
                             ("Jingjuan Xu", ["Jing-Juan Xu"]),
                             ("Milan Delor-Smith", []), ("M. Delor", [])):
            p = SimpleNamespace(authors=[SimpleNamespace(name=name)])
            annotate_followed([p], CATALOG)
            self.assertEqual(p.followed_authors, labels)

    def test_priority_applies_before_cap_and_does_not_change_score(self):
        first = SimpleNamespace(title="High score", score=9)
        tracked = SimpleNamespace(title="Low score", score=2, followed_authors=["Milan Delor"])
        self.assertEqual(select_recommendations([first, tracked], {}, 1), [tracked])
        self.assertEqual(tracked.score, 2)
        self.assertEqual(select_recommendations([first, tracked], {}, 0), [])

    def test_followed_recent_repeat_does_not_displace_fresh(self):
        first = SimpleNamespace(title="Fresh")
        tracked = SimpleNamespace(title="Old", followed_authors=["Milan Delor"])
        today = date(2026, 12, 22)
        history = {k: "2026-12-21" for k in paper_keys(tracked)}
        self.assertEqual(select_recommendations([tracked, first], history, 1, today=today), [first])
        self.assertEqual(tracked.recommendation_status, "repeat_highlight")

    def test_seen_followed_after_cooldown_is_not_new(self):
        tracked = SimpleNamespace(title="Old", followed_authors=["Milan Delor"])
        first = SimpleNamespace(title="Fresh")
        history = {k: "2026-12-01" for k in paper_keys(tracked)}
        self.assertEqual(select_recommendations([first, tracked], history, 1, today=date(2026, 12, 22)), [first])
        self.assertEqual(tracked.recommendation_status, "revisit")

    def test_summary_does_not_claim_full_coverage_after_failure(self):
        status = dict(total=25, checked=8, new_matches=0, shown=0)
        text = summary_text(status)
        self.assertIn("8/25", text)
        self.assertIn("incomplete", text)
        self.assertIn("available sources", text)


class FollowedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        surfaces.SourceWindowTests.setUpClass()
        cls.sources = surfaces.SourceWindowTests.sources

    def test_independent_query_matches_actual_author_and_reuses_window(self):
        session = MagicMock()
        session.get.return_value.status_code = 200
        good = {"type": "journal-article", "title": ["Outside configured journals"],
                "DOI": "10.1234/new", "author": [{"given": "Wei", "family": "Wang",
                "ORCID": "https://orcid.org/0000-0002-4628-1755"}]}
        wrong = {"type": "journal-article", "title": ["Other author"],
                "author": [{"given": "Wei", "family": "Wang",
                            "affiliation": [{"name": "Other University"}]}]}
        session.get.return_value.json.return_value = {"message": {"items": [good, wrong], "total-results": 2}}
        now = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"):
            factory.return_value.__enter__.return_value = session
            papers, checked = self.sources.fetch_followed_papers([WEI], now=now)
        self.assertEqual(checked, 1)
        self.assertEqual([p.title for p in papers], ["Outside configured journals"])
        self.assertEqual(papers[0].followed_authors, [WEI["name"]])
        self.assertEqual(session.get.call_args.args[0], "https://api.crossref.org/works")
        params = session.get.call_args.kwargs["params"]
        self.assertIn("orcid:0000-0002-4628-1755", params["filter"])
        start, end = self.sources.widened_crossref_window(now)
        self.assertIn(self.sources._crossref_timestamp(start), params["filter"])
        self.assertIn(self.sources._crossref_timestamp(end), params["filter"])

    def test_throttling_stops_optional_requests(self):
        session = MagicMock()
        session.get.return_value.status_code = 429
        with patch.object(self.sources.requests, "Session") as factory:
            factory.return_value.__enter__.return_value = session
            result = self.sources.fetch_followed_papers(CATALOG)
        self.assertEqual(result, ([], 0))
        session.get.assert_called_once()

    def test_retry_transient_failures_after_other_researchers(self):
        session = MagicMock()
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"message": {"items": [], "total-results": 0}}
        temporary = MagicMock(status_code=503, headers={})
        session.get.side_effect = [TimeoutError(), temporary, ok, ok, ok]
        specs = CATALOG[:3]
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"):
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers(specs), ([], 3))
        filters = [c.kwargs["params"]["filter"].split(",orcid:")[1] for c in session.get.call_args_list]
        self.assertEqual(filters, [s["orcid"] for s in specs + specs[:2]])
        self.assertEqual(session.get.call_args_list[0].kwargs["timeout"], (3, 8))
        self.assertEqual(session.get.call_args_list[-1].kwargs["timeout"], (3, 12))

    def test_repeated_failure_is_bounded_and_not_counted(self):
        session = MagicMock()
        session.get.side_effect = [ConnectionError(), TimeoutError()]
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"):
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers([DELOR]), ([], 0))
        self.assertEqual(session.get.call_count, 2)

    def test_permanent_error_is_not_retried(self):
        session = MagicMock()
        session.get.return_value.status_code = 400
        session.get.return_value.raise_for_status.side_effect = ValueError()
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"):
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers([DELOR]), ([], 0))
        session.get.assert_called_once()

    def test_service_backoff_does_not_retry(self):
        session = MagicMock()
        session.get.return_value.status_code = 503
        session.get.return_value.headers = {"Retry-After": "120"}
        with patch.object(self.sources.requests, "Session") as factory:
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers(CATALOG), ([], 0))
        session.get.assert_called_once()

    def test_budget_exhaustion_skips_retry(self):
        session = MagicMock()
        clock = [0]
        def timeout(*args, **kwargs):
            clock[0] += 8
            raise TimeoutError()
        session.get.side_effect = timeout
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"), patch.object(self.sources.time, "monotonic", side_effect=lambda: clock[0]):
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers([DELOR], budget_seconds=8), ([], 0))
        session.get.assert_called_once()

    def test_time_budget_and_truncated_result_status(self):
        session = MagicMock()
        session.get.return_value.status_code = 200
        session.get.return_value.json.return_value = {"message": {"items": [], "total-results": 101}}
        with patch.object(self.sources.requests, "Session") as factory, patch.object(self.sources.time, "sleep"):
            factory.return_value.__enter__.return_value = session
            self.assertEqual(self.sources.fetch_followed_papers([DELOR]), ([], 0))
            session.get.reset_mock()
            self.assertEqual(self.sources.fetch_followed_papers(CATALOG, budget_seconds=0), ([], 0))
            session.get.assert_not_called()

    def test_duplicate_keeps_exact_match_when_journal_replaces_preprint(self):
        arxiv = SimpleNamespace(title="Same paper", journal="arXiv", doi=None,
                                followed_authors=["Milan Delor"])
        journal = SimpleNamespace(title="Same paper", journal="Nature", doi="10.1/a")
        self.assertEqual(self.sources.deduplicate_papers([arxiv, journal]), [journal])
        self.assertEqual(journal.followed_authors, ["Milan Delor"])


class FollowedDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        surfaces.EmailTests.setUpClass()
        cls.email = surfaces.EmailTests.email

    def test_email_orders_sections_and_escapes_names(self):
        tracked = example_paper(title="Low score followed", followed_authors=["Milan Delor", "<bad>"])
        ordinary = example_paper(title="High score ordinary")
        status = dict(total=25, checked=24, new_matches=1, shown=1)
        with patch.object(self.email.time, "sleep"):
            html = self.email.render_email([tracked, ordinary], followed_status=status)
        self.assertLess(html.index("Low score followed"), html.index("High score ordinary"))
        self.assertIn("24/25", html)
        self.assertIn("&lt;bad&gt;", html)
        self.assertNotIn("<bad>", html)

    def test_date_specific_archive_status_and_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            tracked = example_paper(followed_authors=["Milan Delor"])
            status = dict(total=25, checked=25, new_matches=1, shown=1)
            first_day = date(2026, 12, 22)
            first = build_daily_payload([tracked], first_day, followed_status=status)
            publish_daily_payload(first, folder)
            later = example_paper(followed_authors=[], recommendation_status="repeat_highlight")
            second = build_daily_payload([later], date(2026, 12, 23))
            index = json.loads(publish_daily_payload(second, folder).read_text())
            self.assertEqual(index["days"][1]["followed_status"], status)
            paper = index["papers"][0]
            self.assertEqual(paper["followed_authors"], [])
            self.assertEqual(paper["recommendations_by_date"]["2026-12-22"]["followed_authors"], ["Milan Delor"])
            self.assertEqual(paper["recommendations_by_date"]["2026-12-23"]["followed_authors"], [])


if __name__ == "__main__":
    unittest.main()

"""Job Bank Canada client: searches federal government, defence and private postings (read-only).

Parses search results and individual postings using Job Bank's public HTML and Schema.org metadata.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from job_assistant.discovery.sources import Posting, html_to_text

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
BASE_URL = "https://www.jobbank.gc.ca"
SEARCH_URL = f"{BASE_URL}/jobsearch/jobsearch"

# Standard search terms mapped to candidate's target roles and government targets
DEFAULT_JOBBANK_QUERIES = [
    {"query": "Java", "location": "Toronto, ON"},
    {"query": "Java", "location": "Mississauga, ON"},
    {"query": "Java", "location": "Markham, ON"},
    {"query": "Java", "location": "Waterloo, ON"},
    {"query": "Java", "location": "Ottawa, ON"},
    {"query": "Java", "location": "Remote"},
    {"query": "Java Developer", "location": "Canada"},
    {"query": "Application Support Java", "location": "Toronto, ON"},
    {"query": "Integration Developer Java", "location": "Toronto, ON"},
]

INDEED_RSS_CITIES = (
    "Toronto, ON",
    "Mississauga, ON",
    "Markham, ON",
    "Waterloo, ON",
    "Ottawa, ON",
    "Remote",
)


def search_indeed_rss(
    cities: tuple[str, ...] = INDEED_RSS_CITIES,
    query: str = "Java",
    client: httpx.Client | None = None,
) -> tuple[list[Posting], list[str]]:
    """Fetch public Indeed Canada RSS feeds for `query` across Ontario/Remote cities (non-fatal)."""
    import xml.etree.ElementTree as ET

    own = client is None
    client = client or httpx.Client(timeout=12, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    postings: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    try:
        for city in cities:
            try:
                r = client.get("https://ca.indeed.com/rss", params={"q": query, "l": city, "sort": "date"})
                if r.status_code != 200 or "<rss" not in r.text.lower():
                    errors.append(f"Indeed RSS ({city}): HTTP {r.status_code}")
                    continue
                root = ET.fromstring(r.text)
                for item in root.findall(".//item"):
                    link = (item.findtext("link") or "").strip()
                    if not link or link in seen:
                        continue
                    seen.add(link)
                    raw_title = (item.findtext("title") or "").strip()
                    parts = [p.strip() for p in raw_title.rsplit(" - ", 2)]
                    title = parts[0] if parts else raw_title
                    company = parts[1] if len(parts) >= 2 else ""
                    loc = parts[2] if len(parts) >= 3 else city
                    desc = html_to_text(item.findtext("description") or "")
                    pub = (item.findtext("pubDate") or "").strip()
                    postings.append(Posting(
                        source="indeed-rss",
                        company=company,
                        title=title,
                        location=loc,
                        url=link,
                        text=desc,
                        posted_at=pub[:16],
                    ))
            except Exception as e:
                errors.append(f"Indeed RSS ({city}): {e}")
    finally:
        if own:
            client.close()
    return postings, errors


def fetch_job_detail(client: httpx.Client, job_id: str) -> dict[str, str]:
    """Fetch the full description and structured metadata for a Job Bank job posting."""
    url = f"{BASE_URL}/jobsearch/jobposting/{job_id}"
    try:
        r = client.get(url, timeout=15)
        if r.status_code != 200:
            return {}
        text = r.text

        title_m = re.search(r'<span[^>]*property="title"[^>]*>([^<]+)</span>', text)
        biz_m = re.search(r'<span[^>]*property="hiringOrganization"[^>]*>(.*?)</span>', text, re.DOTALL)
        loc_m = re.search(r'<span[^>]*property="joblocation"[^>]*>(.*?)</span>', text, re.DOTALL)
        date_m = re.search(r'<span[^>]*property="datePosted"[^>]*>([^<]+)</span>', text)
        desc_m = re.search(r'<div[^>]*property="description"[^>]*>(.*?)</div>', text, re.DOTALL)

        title = title_m.group(1).strip() if title_m else ""
        company = html_to_text(biz_m.group(1)) if biz_m else ""
        location = html_to_text(loc_m.group(1)) if loc_m else ""
        posted = date_m.group(1).strip() if date_m else ""
        raw_desc = desc_m.group(1) if desc_m else ""
        description = html_to_text(raw_desc) if raw_desc else ""

        return {
            "title": title,
            "company": company,
            "location": location,
            "posted": posted,
            "description": description,
            "url": url,
        }
    except Exception as e:
        logger.debug("Could not fetch Job Bank detail %s: %s", job_id, e)
        return {}


def search_jobbank(
    queries: list[dict[str, str]] | None = None,
    limit_per_query: int = 5,
    client: httpx.Client | None = None,
) -> tuple[list[Posting], list[str]]:
    """Search Job Bank across queries and return structured Postings with full descriptions."""
    own_client = client is None
    client = client or httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    postings: list[Posting] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    target_queries = queries or DEFAULT_JOBBANK_QUERIES
    consecutive_errors = 0

    try:
        for q_item in target_queries:
            query = q_item["query"]
            location = q_item.get("location", "")
            params = {"searchstring": query}
            if location:
                params["locationstring"] = location

            try:
                r = client.get(SEARCH_URL, params=params, timeout=6)
                if r.status_code != 200:
                    errors.append(f"JobBank search '{query}': HTTP {r.status_code}")
                    consecutive_errors += 1
                    if consecutive_errors >= 2:
                        break
                    continue
                consecutive_errors = 0

                articles = re.findall(r'<article[^>]*id="article-(\d+)"[^>]*>(.*?)</article>', r.text, re.DOTALL)
                for aid, body in articles[:limit_per_query]:
                    if aid in seen_ids:
                        continue
                    seen_ids.add(aid)

                    # Extract card fallback info
                    title_m = re.search(r'<span class="noctitle">\s*([^<]+)\s*</span>', body)
                    biz_m = re.search(r'<li class="business">\s*([^<]+)\s*</li>', body)
                    loc_m = re.search(r'<li class="location">\s*([^<]+)\s*</li>', body)
                    date_m = re.search(r'<li class="date">\s*([^<]+)\s*</li>', body)

                    fallback_title = title_m.group(1).strip() if title_m else "IT Position"
                    fallback_company = (
                        biz_m.group(1).strip()
                        if biz_m
                        else "Department of National Defence" if "Defence" in query else "Government of Canada"
                    )
                    fallback_loc = loc_m.group(1).strip() if loc_m else location or "Canada"
                    fallback_posted = date_m.group(1).strip() if date_m else ""

                    # Fetch full JD
                    detail = fetch_job_detail(client, aid)
                    title = detail.get("title") or fallback_title
                    company = detail.get("company") or fallback_company
                    loc = detail.get("location") or fallback_loc
                    posted = detail.get("posted") or fallback_posted
                    desc = detail.get("description") or f"{title} at {company} ({loc})"
                    url = f"{BASE_URL}/jobsearch/jobposting/{aid}"

                    postings.append(
                        Posting(
                            source="jobbank",
                            company=company,
                            title=title,
                            location=loc,
                            url=url,
                            text=desc,
                            posted_at=posted,
                        )
                    )
            except Exception as e:
                errors.append(f"JobBank '{query}': {e}")
                consecutive_errors += 1
                if consecutive_errors >= 2:
                    break
    finally:
        if own_client:
            client.close()

    return postings, errors

"""Canada Enterprise Watchlist & LinkedIn Toronto/GTA (Hybrid, Onsite, Remote) discovery.

1. LinkedIn Canada searches for 'Toronto, Ontario, Canada' (covering GTA: Mississauga, Markham,
   North York, Vaughan, Oakville) across Hybrid (f_WT=3), Onsite (f_WT=1), and Remote (f_WT=2)
   for the 13 target role queries.
2. Canadian Enterprise Watchlist:
   - Insurers: Manulife, Sun Life, Canada Life, Aviva Canada
   - Banks: RBC, CIBC, BMO
   - Sobeys (Empire Company) — high-priority referral ('referral: Sobeys friend', +25 boost)
   Queries each company's real ATS (Workday CXS JSON API / SuccessFactors careers page) with a
   non-fatal LinkedIn company-search fallback when the ATS blocks scraping or returns 0 jobs.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

import httpx

from job_assistant.discovery.sources import USER_AGENT, Posting, html_to_text

logger = logging.getLogger(__name__)

LINKEDIN_TORONTO_LOCATION = "Toronto, Ontario, Canada"

# f_WT values in LinkedIn Jobs: 1 = Onsite, 2 = Remote, 3 = Hybrid
LINKEDIN_WORK_MODES: tuple[tuple[str, str], ...] = (
    ("3", "Hybrid"),
    ("1", "Onsite"),
    ("2", "Remote"),
)

CANADA_LINKEDIN_QUERIES: tuple[str, ...] = (
    "Java Developer",
    "Java Backend Developer",
    "Software Developer Java",
    "Oracle PL/SQL Developer",
    "Application Support Analyst",
    "Production Support Analyst",
    "Business Analyst",
    "Business Systems Analyst",
    "Technical Business Analyst",
    "Data Analyst",
    "BI Developer",
    "QA Analyst",
    "Implementation Consultant",
)

SOBEYS_RE = re.compile(
    r"\b(?:sobeys|empire\s+company|voil[aà]\s+by\s+sobeys|safeway\s+canada|freshco|farm\s+boy)\b",
    re.IGNORECASE,
)
SOBEYS_REFERRAL_TAG = "referral: Sobeys friend"
SOBEYS_PRIORITY_BOOST = 25


def is_sobeys_company(company: str, text: str = "") -> bool:
    """True when the posting belongs to Sobeys / Empire Company."""
    return bool(SOBEYS_RE.search(f"{company or ''} {text[:300]}"))


def detect_work_mode(location: str, text: str = "", default: str = "Hybrid/Onsite") -> str:
    """Classify a posting's work mode into 'Remote', 'Hybrid', or 'Onsite'."""
    blob = f"{location} {text[:1200]}".lower()
    if re.search(r"\b(?:hybrid|hybride|2\s+days|3\s+days)\b", blob):
        return "Hybrid"
    if re.search(r"\b(?:100%\s+remote|fully\s+remote|remote\s*[-–—,/]?\s*canada|\(remote\)|t[ée]l[ée]travail)\b", blob):
        return "Remote"
    if re.search(r"\b(?:on[- ]?site|in[- ]?office|presencial)\b", blob):
        return "Onsite"
    if "remote" in blob:
        return "Remote"
    return default


@dataclass(frozen=True)
class EnterpriseEmployer:
    name: str
    category: str  # "insurer" | "bank" | "referral"
    company_pattern: re.Pattern[str]
    workday_cxs_url: str = ""
    workday_site_url: str = ""
    careers_search_url: str = ""
    search_terms: tuple[str, ...] = ("Java", "Business Systems Analyst", "Business Analyst", "Application Support", "Data Analyst", "BI", "QA")


CANADA_ENTERPRISE_WATCHLIST: tuple[EnterpriseEmployer, ...] = (
    EnterpriseEmployer(
        name="Manulife",
        category="insurer",
        company_pattern=re.compile(r"\bmanulife\b", re.IGNORECASE),
        workday_cxs_url="https://manulife.wd3.myworkdayjobs.com/wday/cxs/manulife/MFCJH_Jobs/jobs",
        workday_site_url="https://manulife.wd3.myworkdayjobs.com/en-US/MFCJH_Jobs",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="Sun Life",
        category="insurer",
        company_pattern=re.compile(r"\bsun\s*life\b", re.IGNORECASE),
        workday_cxs_url="https://sunlife.wd3.myworkdayjobs.com/wday/cxs/sunlife/Experienced/jobs",
        workday_site_url="https://sunlife.wd3.myworkdayjobs.com/en-US/Experienced",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="Canada Life",
        category="insurer",
        company_pattern=re.compile(r"\bcanada\s*life\b", re.IGNORECASE),
        workday_cxs_url="https://canadalife.wd3.myworkdayjobs.com/wday/cxs/canadalife/External/jobs",
        workday_site_url="https://canadalife.wd3.myworkdayjobs.com/en-US/External",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="Aviva Canada",
        category="insurer",
        company_pattern=re.compile(r"\baviva\b", re.IGNORECASE),
        workday_cxs_url="https://aviva.wd1.myworkdayjobs.com/wday/cxs/aviva/External/jobs",
        workday_site_url="https://aviva.wd1.myworkdayjobs.com/en-US/External",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="RBC",
        category="bank",
        company_pattern=re.compile(r"\b(?:rbc|royal\s+bank(?:\s+of\s+canada)?)\b", re.IGNORECASE),
        workday_cxs_url="https://rbc.wd3.myworkdayjobs.com/wday/cxs/rbc/RBCGLOBAL1/jobs",
        workday_site_url="https://jobs.rbc.com/ca/en/job",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="CIBC",
        category="bank",
        company_pattern=re.compile(r"\bcibc\b", re.IGNORECASE),
        workday_cxs_url="https://cibc.wd3.myworkdayjobs.com/wday/cxs/cibc/search/jobs",
        workday_site_url="https://cibc.wd3.myworkdayjobs.com/en-US/search",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="BMO",
        category="bank",
        company_pattern=re.compile(r"\b(?:bmo|bank\s+of\s+montreal)\b", re.IGNORECASE),
        workday_cxs_url="https://bmo.wd3.myworkdayjobs.com/wday/cxs/bmo/External/jobs",
        workday_site_url="https://bmo.wd3.myworkdayjobs.com/en-US/External",
        search_terms=("Java Developer", "Business Systems Analyst", "Application Support Analyst", "Data Analyst"),
    ),
    EnterpriseEmployer(
        name="Sobeys",
        category="referral",
        company_pattern=SOBEYS_RE,
        careers_search_url="https://jobs.sobeyscareers.com/search/?createNewAlert=false&q={q}&optionsFacetsDD_country=CA",
        search_terms=("Developer", "Analyst", "Support", "Data", "Technology"),
    ),
)

_CARD_RE = re.compile(
    r'<a[^>]+class="[^"]*base-card__full-link[^"]*"[^>]+href="([^"?]+)(?:\?[^"]*)?"[^>]*>.*?'
    r'<h3[^>]+class="[^"]*base-search-card__title[^"]*"[^>]*>(.*?)</h3>.*?'
    r'<h4[^>]+class="[^"]*base-search-card__subtitle[^"]*"[^>]*>(.*?)</h4>.*?'
    r'<span[^>]+class="[^"]*job-search-card__location[^"]*"[^>]*>(.*?)</span>',
    re.IGNORECASE | re.DOTALL,
)


def _parse_linkedin_cards(html: str, work_mode_label: str, source_tag: str) -> list[Posting]:
    out: list[Posting] = []
    seen: set[str] = set()
    for m in _CARD_RE.finditer(html):
        url = m.group(1).strip()
        if url in seen:
            continue
        seen.add(url)
        title = html_to_text(m.group(2)).strip()
        company = html_to_text(m.group(3)).strip()
        loc = html_to_text(m.group(4)).strip() or LINKEDIN_TORONTO_LOCATION
        tail = html[m.end(): m.end() + 450]
        m_dt = re.search(r'<time[^>]+datetime="(\d{4}-\d{2}-\d{2})"', tail, re.I)
        posted_at = m_dt.group(1) if m_dt else ""
        out.append(Posting(
            source=source_tag,
            company=company,
            title=title,
            location=f"{loc} ({work_mode_label})",
            url=url,
            text=f"{title} at {company} ({loc}, {work_mode_label}).",
            posted_at=posted_at,
        ))
    return out


def _linkedin_get(client: httpx.Client, url: str, delay: float = 0.65) -> httpx.Response:
    """Polite LinkedIn guest search GET with pause and single retry on HTTP 429."""
    if delay > 0:
        time.sleep(delay)
    r = client.get(url)
    if r.status_code == 429:
        time.sleep(2.2)
        r = client.get(url)
    return r


def queries_for_roles(
    roles: list[Any] | None,
    default_queries: tuple[str, ...] = CANADA_LINKEDIN_QUERIES,
    max_queries: int = 12,
) -> tuple[str, ...]:
    """Return role search queries: uses `default_queries` for the Java profile, or derives queries from `roles.toml` for any other career profile."""
    if not roles:
        return default_queries
    is_java = any("java" in getattr(r, "id", "").lower() or "java" in getattr(r, "name", "").lower() for r in roles)
    if is_java:
        return default_queries
    derived: list[str] = []
    for r in roles:
        hl = getattr(r, "headline", "")
        if hl and hl not in derived:
            derived.append(hl)
        for kw in getattr(r, "title_keywords", [])[:3]:
            if kw and kw not in derived:
                derived.append(kw)
    return tuple(derived[:max_queries]) if derived else default_queries


def fetch_linkedin_toronto_gta(
    client: httpx.Client | None = None,
    queries: tuple[str, ...] = CANADA_LINKEDIN_QUERIES,
    work_modes: tuple[tuple[str, str], ...] = LINKEDIN_WORK_MODES,
) -> tuple[list[Posting], list[str]]:
    """Fetch LinkedIn Toronto/GTA postings for Hybrid (f_WT=3), Onsite (f_WT=1), and Remote (f_WT=2)."""
    own = client is None
    client = client or httpx.Client(timeout=10, headers={"User-Agent": USER_AGENT})
    out: list[Posting] = []
    errors: list[str] = []
    seen_urls: set[str] = set()
    try:
        for f_wt, mode_label in work_modes:
            source_tag = f"linkedin-toronto-{mode_label.lower()}"
            for kw in queries:
                try:
                    url = (
                        "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
                        f"?keywords={quote_plus(kw)}&location={quote_plus(LINKEDIN_TORONTO_LOCATION)}"
                        f"&f_WT={f_wt}&f_TPR=r1209600&start=0"
                    )
                    r = _linkedin_get(client, url, delay=0.55)
                    if r.status_code == 200:
                        for p in _parse_linkedin_cards(r.text, mode_label, source_tag):
                            if p.url not in seen_urls:
                                seen_urls.add(p.url)
                                out.append(p)
                    else:
                        errors.append(f"LinkedIn Toronto ({mode_label} / {kw}): HTTP {r.status_code}")
                except Exception as e:
                    errors.append(f"LinkedIn Toronto ({mode_label} / {kw}): {e}")
    finally:
        if own:
            client.close()
    return out, errors


def _fetch_workday_cxs(employer: EnterpriseEmployer, client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Query a company's public Workday CXS JSON endpoint."""
    if not employer.workday_cxs_url:
        return [], []
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": USER_AGENT}
    for term in ("Java", "Business Systems Analyst", "Application Support", "Data Analyst"):
        try:
            r = client.post(
                employer.workday_cxs_url,
                json={"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": term},
                headers=headers,
            )
            if r.status_code != 200:
                errors.append(f"{employer.name} Workday ({term}): HTTP {r.status_code}")
                break
            data = r.json()
            for jp in data.get("jobPostings") or []:
                title = str(jp.get("title") or "").strip()
                ext_path = str(jp.get("externalPath") or "").strip()
                loc = str(jp.get("locationsText") or "Toronto, ON").strip()
                if not title or not ext_path:
                    continue
                url = f"{employer.workday_site_url.rstrip('/')}/{ext_path.lstrip('/')}"
                if url in seen:
                    continue
                seen.add(url)
                bullets = " ".join(str(b) for b in (jp.get("bulletFields") or []))
                out.append(Posting(
                    source=f"watchlist:{employer.name.lower().replace(' ', '-')}",
                    company=employer.name,
                    title=title,
                    location=loc,
                    url=url,
                    text=f"{title} at {employer.name} ({loc}). {bullets}",
                ))
        except Exception as e:
            errors.append(f"{employer.name} Workday ({term}): {e}")
            break
    return out, errors


def _fetch_sobeys_careers(employer: EnterpriseEmployer, client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Query Sobeys (Empire Company) SuccessFactors careers portal regardless of attribute order."""
    if not employer.careers_search_url:
        return [], []
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    # Match any <a ... href="/job/..." ...>Title</a> regardless of attribute order
    link_re = re.compile(
        r'<a[^>]+href="(/job/[^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    loc_re = re.compile(r'<span[^>]+class="[^"]*jobLocation[^"]*"[^>]*>(.*?)</span>', re.IGNORECASE | re.DOTALL)
    for term in ("Analyst", "Developer", "Java", "Support", "Data", "Technology"):
        try:
            url = employer.careers_search_url.format(q=quote_plus(term))
            r = client.get(url, follow_redirects=True)
            if r.status_code != 200:
                errors.append(f"Sobeys Careers ({term}): HTTP {r.status_code}")
                break
            locs = [html_to_text(m.group(1)).strip() for m in loc_re.finditer(r.text)]
            for idx, m in enumerate(link_re.finditer(r.text)):
                title = html_to_text(m.group(2)).strip()
                if not title or len(title) < 4:
                    continue
                job_url = f"https://jobs.sobeyscareers.com{m.group(1).strip()}"
                if job_url in seen:
                    continue
                seen.add(job_url)
                loc = locs[idx] if idx < len(locs) and locs[idx] else "Mississauga / Stellarton, Canada"
                out.append(Posting(
                    source="watchlist:sobeys",
                    company="Sobeys",
                    title=title,
                    location=loc,
                    url=job_url,
                    text=f"{title} at Sobeys (Empire Company) — {loc}. Referral available ({SOBEYS_REFERRAL_TAG}).",
                ))
        except Exception as e:
            errors.append(f"Sobeys Careers ({term}): {e}")
            break
    return out, errors


def _fetch_linkedin_company_fallback(
    employer: EnterpriseEmployer,
    client: httpx.Client,
) -> tuple[list[Posting], list[str]]:
    """Non-fatal LinkedIn company search fallback for an enterprise employer in Canada."""
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    source_tag = f"watchlist:{employer.name.lower().replace(' ', '-')}"
    for term in employer.search_terms:
        kw = f"{employer.name} {term}"
        try:
            url = (
                "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
                f"?keywords={quote_plus(kw)}&location={quote_plus('Canada')}&f_TPR=r2592000&start=0"
            )
            r = _linkedin_get(client, url, delay=0.65)
            if r.status_code == 200:
                for p in _parse_linkedin_cards(r.text, "Hybrid/Onsite", source_tag):
                    if employer.company_pattern.search(p.company or "") and p.url not in seen:
                        seen.add(p.url)
                        out.append(Posting(
                            source=source_tag,
                            company=employer.name,
                            title=p.title,
                            location=p.location,
                            url=p.url,
                            text=p.text,
                        ))
            else:
                errors.append(f"{employer.name} LinkedIn fallback ({term}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"{employer.name} LinkedIn fallback ({term}): {e}")
    return out, errors


def fetch_canada_enterprise_watchlist(
    client: httpx.Client | None = None,
    employers: tuple[EnterpriseEmployer, ...] = CANADA_ENTERPRISE_WATCHLIST,
) -> tuple[list[Posting], dict[str, int], list[str]]:
    """Fetch postings across all 8 Canada Enterprise Watchlist employers (ATS + LinkedIn fallback).

    Returns (postings, per_employer_counts, errors). Never raises.
    """
    own = client is None
    client = client or httpx.Client(timeout=10, headers={"User-Agent": USER_AGENT})
    all_postings: list[Posting] = []
    counts: dict[str, int] = {}
    errors: list[str] = []
    seen_urls: set[str] = set()
    try:
        for emp in employers:
            emp_postings: list[Posting] = []
            if emp.workday_cxs_url:
                wp, we = _fetch_workday_cxs(emp, client)
                emp_postings.extend(wp)
                errors.extend(we)
            if emp.careers_search_url:
                sp, se = _fetch_sobeys_careers(emp, client)
                emp_postings.extend(sp)
                errors.extend(se)
            # Always supplement / fall back via LinkedIn company search if ATS returned < 3 matching postings
            if len(emp_postings) < 3:
                lp, le = _fetch_linkedin_company_fallback(emp, client)
                emp_postings.extend(lp)
                errors.extend(le)

            unique_emp: list[Posting] = []
            for p in emp_postings:
                if p.url and p.url in seen_urls:
                    continue
                if p.url:
                    seen_urls.add(p.url)
                unique_emp.append(p)
            counts[emp.name] = len(unique_emp)
            all_postings.extend(unique_emp)
    finally:
        if own:
            client.close()
    return all_postings, counts, errors

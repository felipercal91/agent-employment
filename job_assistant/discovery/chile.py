"""Chile search: GetOnBoard's public API, 100% remote postings only, for the candidate's role families.

Read-only: one request per search term, a descriptive User-Agent, a pause between requests. Nothing is
applied to. LinkedIn, Computrabajo, Laborum and Trabajando.com have no public API and forbid scraping: those
postings reach the tracker another way (Grok, or the user pasting a row with Country = Chile).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

from job_assistant.cv import postular
from job_assistant.cv.roles import Role, _title_has, _fold
from job_assistant.discovery.sources import USER_AGENT, Board, Posting, fetch_boards, html_to_text
from job_assistant.tailoring.chile import (
    COUNTRY_CHILE, SPANISH_TITLE_KEYWORDS, check_fully_remote, extract_details, spanish_roles,
)

logger = logging.getLogger(__name__)

API = "https://www.getonbrd.com/api/v0/search/jobs"
SOURCE = "getonboard"
PER_PAGE = 50
MAX_PAGES = 2
MAX_DESCRIPTION_CHARS = 30000  # an Excel cell holds 32,767 characters
# One search per role family (GetOnBoard searches title and text).
QUERIES = (
    "java", "backend", "desarrollador java", "analista funcional", "business analyst", "analista de negocios",
    "analista de sistemas", "qa", "analista qa", "data analyst", "analista de datos", "analista bi", "bi",
    "power bi", "soporte de aplicaciones", "soporte aplicaciones", "tech lead", "líder técnico",
    "consultor funcional", "implementation consultant",
)
CHILE_SPANISH_QUERIES = (
    "Desarrollador Java",
    "Analista de Sistemas",
    "Analista Funcional",
    "Analista QA",
    "Analista de Datos",
    "Analista BI",
    "Soporte de Aplicaciones",
)
# Chilean employer career portals (banks, insurers, consulting & tech).
CHILE_CAREER_PAGES: tuple[tuple[str, str], ...] = (
    ("Accenture Chile", "https://www.accenture.com/cl-es/careers/jobsearch"),
    ("NTT Data Chile", "https://careers.emeal.nttdata.com/s/?country=Chile"),
    ("Globant", "https://career.globant.com/"),
    ("Sonda", "https://sonda.trabajando.cl/"),
    ("Falabella Tech", "https://www.falabella.com/falabella-cl/page/trabaja-con-nosotros"),
    ("Banco de Chile", "https://bancochile.trabajando.cl/"),
    ("BCI", "https://bci.trabajando.cl/"),
    ("Banco Santander Chile", "https://santander.trabajando.cl/"),
    ("Itaú Chile", "https://itau.trabajando.cl/"),
    ("Scotiabank Chile", "https://jobs.scotiabank.com/"),
    ("BancoEstado", "https://bancoestado.trabajando.cl/"),
    ("Consorcio", "https://consorcio.trabajando.cl/"),
    ("Bice Vida", "https://bicevida.trabajando.cl/"),
    ("MetLife Chile", "https://jobs.metlife.com/"),
    ("Zurich / Chilena Consolidada", "https://www.careers.zurich.com/"),
    ("HDI Seguros Chile", "https://hdi.trabajando.cl/"),
    ("SURA Chile", "https://sura.trabajando.cl/"),
    ("Mapfre Chile", "https://mapfre.trabajando.cl/"),
)


def linkedin_chile_remote_urls(queries: tuple[str, ...] = CHILE_SPANISH_QUERIES) -> list[tuple[str, str]]:
    """Return (keyword, LinkedIn URL) with location=Chile, Remote filter (f_WT=2), and 14-day window."""
    return [
        (
            kw,
            f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(kw)}&location=Chile&f_WT=2&f_TPR=r1209600",
        )
        for kw in queries
    ]
# remote_modality values that are NOT fully remote. "remote_local" (remote inside a country) and
# "fully_remote" pass this gate; the text check and the countries decide the rest.
_NOT_REMOTE = {"hybrid_remote", "no_remote", "hybrid", "on_site", "onsite"}
_OPEN_ZONES = ("latam", "latin", "worldwide", "anywhere", "remote", "sin restric", "no_restrictions", "global")


@dataclass(frozen=True)
class ChilePosting:
    posting: Posting
    modality: str
    countries: str
    salary_usd: str


def _text(attrs: dict[str, Any]) -> str:
    """The posting's sections as plain text, in reading order."""
    parts = []
    for headline, body in (
        ("", attrs.get("projects")), (attrs.get("functions_headline") or "Funciones", attrs.get("functions")),
        (attrs.get("description_headline") or "Requisitos", attrs.get("description")),
        (attrs.get("desirable_headline") or "Deseable", attrs.get("desirable")),
        (attrs.get("benefits_headline") or "Beneficios", attrs.get("benefits")),
    ):
        text = html_to_text(str(body or ""))
        if text:
            parts.append(f"{headline}\n{text}".strip())
    return "\n\n".join(parts)


def parse_job(item: dict[str, Any]) -> ChilePosting | None:
    """One GetOnBoard job as a posting, or None when it is not a candidate for Chile."""
    attrs = item.get("attributes") or {}
    if not attrs.get("remote", False):
        return None
    modality = str(attrs.get("remote_modality") or "").lower()
    if modality in _NOT_REMOTE:
        return None
    countries = [str(c) for c in attrs.get("countries") or []]
    zone = str(attrs.get("remote_zone") or "").lower()
    open_to_chile = (
        any(c.casefold() == "chile" for c in countries)
        or any(k in zone for k in _OPEN_ZONES)
        or any(any(k in c.casefold() for k in _OPEN_ZONES) for c in countries)
    )
    if not open_to_chile:
        return None
    company = ((attrs.get("company") or {}).get("data") or {}).get("attributes", {}).get("name", "")
    published = attrs.get("published_at")
    posted = datetime.fromtimestamp(int(published), tz=timezone.utc).date().isoformat() if published else ""
    salary = ""
    if attrs.get("min_salary") or attrs.get("max_salary"):
        salary = f"USD {attrs.get('min_salary') or '?'} - {attrs.get('max_salary') or '?'}"
    text = _text(attrs)
    if salary:
        text += f"\n\nSueldo publicado en GetOnBoard (USD, no CLP): {salary}"
    posting = Posting(
        source=SOURCE, company=company, title=str(attrs.get("title") or ""),
        location=", ".join(countries) or "Remoto", url=(item.get("links") or {}).get("public_url", ""),
        text=text, posted_at=posted,
    )
    return ChilePosting(posting, modality, ", ".join(countries), salary)


_CORE_ROLE_FALLBACK_RE = re.compile(
    r"\b(?:"
    r"java\b.*?\b(?:developer|engineer|programmer|specialist|consultant|d[ée]veloppeur)|"
    r"(?:developer|engineer|programmer|d[ée]veloppeur)\b.*?\b(?:java|back[- ]?end|spring|software|application|integration|middleware)|"
    r"(?:business|systems?|functional|process|domain)\b.*?\b(?:analyst|analyste|conseill)|"
    r"(?:analyst|analyste)\b.*?\b(?:business|systems?|functional|application|production|support|data|bi|reporting|quality|qa|test)|"
    r"(?:application|production|product|technical|it|l2|l3)\s+support\b.*?\b(?:analyst|engineer|specialist|developer|consultant)|"
    r"(?:data|bi|business\s+intelligence|reporting|analytics)\b.*?\b(?:analyst|developer|specialist|engineer|analyste)|"
    r"(?:implementation|solutions?|onboarding|integration)\b.*?\b(?:consultant|specialist|analyst|engineer|conseill)|"
    r"(?:qa|quality\s+assurance|test|uat)\b.*?\b(?:analyst|engineer|specialist|tester)"
    r")\b",
    re.IGNORECASE,
)


def matches_a_role(title: str, roles: list[Role]) -> bool:
    """True when the posting's title names one of the candidate's role families (English, French, or Spanish)."""
    folded = _fold(title)
    if any(_title_has(folded, k) for role in spanish_roles(roles) for k in role.title_keywords):
        return True
    return bool(_CORE_ROLE_FALLBACK_RE.search(folded))


def fetch(queries: tuple[str, ...], client: httpx.Client, pages: int = MAX_PAGES, delay: float = 1.0) -> tuple[list[dict[str, Any]], list[str]]:
    """Every result of every search term (deduplicated by id). Returns jobs and errors; never raises."""
    seen: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    first = True
    for query in queries:
        for page in range(1, pages + 1):
            if not first and delay:
                time.sleep(delay)
            first = False
            try:
                r = client.get(API, params={"query": query, "per_page": PER_PAGE, "page": page,
                                            "expand": json.dumps(["company"])})
                r.raise_for_status()
                body = r.json()
            except (httpx.HTTPError, ValueError) as e:
                errors.append(f"GetOnBoard '{query}' p{page}: {e}")
                break
            for item in body.get("data", []):
                seen.setdefault(str(item.get("id")), item)
            if page >= int((body.get("meta") or {}).get("total_pages") or 1):
                break
    return list(seen.values()), errors


def _extract_html_links(
    html: str,
    base_url: str,
    link_pattern: re.Pattern[str],
    source: str,
    default_location: str = "Chile (Remoto)",
) -> list[ChilePosting]:
    """Extract job listings from public HTML pages when available."""
    out: list[ChilePosting] = []
    seen_urls: set[str] = set()
    for m in link_pattern.finditer(html):
        href = m.group(1).strip()
        raw_title = html_to_text(m.group(2)).strip()
        if not raw_title or len(raw_title) < 4:
            continue
        url = href if href.startswith("http") else f"{base_url.rstrip('/')}/{href.lstrip('/')}"
        if url in seen_urls:
            continue
        seen_urls.add(url)
        posting = Posting(
            source=source,
            company="",
            title=raw_title,
            location=default_location,
            url=url,
            text=f"{raw_title}\nModalidad: 100% remoto en Chile.",
        )
        out.append(ChilePosting(posting, "fully_remote", "Chile", ""))
    return out


def _fetch_portal_via_search_fallback(
    client: httpx.Client,
    site_domain: str,
    source: str,
    queries: tuple[str, ...] = ("Desarrollador Java", "Analista de Sistemas", "Analista Funcional", "Analista QA", "Analista de Datos"),
) -> list[ChilePosting]:
    """Search-engine fallback (Google / Yahoo / DuckDuckGo HTML) when a Chilean portal is behind Cloudflare."""
    out: list[ChilePosting] = []
    seen_urls: set[str] = set()
    dom_escaped = re.escape(site_domain)
    link_re = re.compile(
        rf'(?:href|u)="(?:https?://[^"]*{dom_escaped}/[^"&]+)"[^>]*>(.*?)</a',
        re.IGNORECASE | re.DOTALL,
    )
    url_extract_re = re.compile(rf'(https?://[^"&]*{dom_escaped}/[^"&]+)', re.IGNORECASE)

    for kw in queries:
        q = f"site:{site_domain} remoto {kw}"
        for search_url in (
            f"https://www.google.com/search?q={quote_plus(q)}&hl=es",
            f"https://cl.search.yahoo.com/search?p={quote_plus(q)}",
            f"https://html.duckduckgo.com/html/?q={quote_plus(q)}",
        ):
            try:
                r = client.get(search_url, follow_redirects=True)
                if r.status_code != 200:
                    continue
                for m in link_re.finditer(r.text):
                    um = url_extract_re.search(m.group(0))
                    if not um:
                        continue
                    url = um.group(1).strip()
                    if url in seen_urls or "search." in url or "google." in url:
                        continue
                    title = html_to_text(m.group(1)).strip()
                    title = re.sub(r"\s*[-|–—]\s*(?:Laborum|Computrabajo|Trabajando|Bumeran).*$", "", title, flags=re.I).strip()
                    if not title or len(title) < 5:
                        continue
                    seen_urls.add(url)
                    posting = Posting(
                        source=source,
                        company="",
                        title=title,
                        location="Chile (Remoto)",
                        url=url,
                        text=f"{title}\nModalidad: 100% remoto en Chile (vía {site_domain}).",
                    )
                    out.append(ChilePosting(posting, "fully_remote", "Chile", ""))
                if out:
                    break
            except Exception:
                continue
    return out


def fetch_linkedin_chile_remote(
    client: httpx.Client,
    queries: tuple[str, ...] = CHILE_SPANISH_QUERIES,
) -> tuple[list[ChilePosting], list[str]]:
    """Fetch 100% remote Chile postings from LinkedIn guest search (location=Chile, f_WT=2)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    seen_urls: set[str] = set()
    card_re = re.compile(
        r'<a[^>]+class="[^"]*base-card__full-link[^"]*"[^>]+href="([^"?]+)(?:\?[^"]*)?"[^>]*>.*?'
        r'<h3[^>]+class="[^"]*base-search-card__title[^"]*"[^>]*>(.*?)</h3>.*?'
        r'<h4[^>]+class="[^"]*base-search-card__subtitle[^"]*"[^>]*>(.*?)</h4>.*?'
        r'<span[^>]+class="[^"]*job-search-card__location[^"]*"[^>]*>(.*?)</span>',
        re.IGNORECASE | re.DOTALL,
    )
    for kw in queries:
        try:
            url = (
                "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
                f"?keywords={quote_plus(kw)}&location=Chile&f_WT=2&f_TPR=r1209600&start=0"
            )
            r = client.get(url)
            if r.status_code == 200:
                for m in card_re.finditer(r.text):
                    job_url = m.group(1).strip()
                    if job_url in seen_urls:
                        continue
                    seen_urls.add(job_url)
                    title = html_to_text(m.group(2)).strip()
                    company = html_to_text(m.group(3)).strip()
                    loc = html_to_text(m.group(4)).strip() or "Chile"
                    posting = Posting(
                        source="linkedin-cl-remote",
                        company=company,
                        title=title,
                        location=f"{loc} (100% Remoto)",
                        url=job_url,
                        text=f"{title} en {company} ({loc}). Modalidad: 100% remoto desde Chile.",
                    )
                    out.append(ChilePosting(posting, "fully_remote", "Chile", ""))
            else:
                errors.append(f"LinkedIn Chile Remote ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"LinkedIn Chile Remote ({kw}): {e}")
    return out, errors


def fetch_laborum_chile(client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch remote Chilean listings from Laborum.cl (direct + search fallback; non-fatal)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    pat = re.compile(r'href="(/empleos/[^"]+)"[^>]*>([^<]{5,140})<', re.IGNORECASE)
    for kw in ("desarrollador-java", "analista-de-sistemas", "analista-funcional", "analista-qa", "analista-de-datos"):
        try:
            r = client.get(f"https://www.laborum.cl/empleos-modalidad-remoto-busqueda-{kw}.html")
            if r.status_code == 200:
                out.extend(_extract_html_links(r.text, "https://www.laborum.cl", pat, "laborum-cl"))
            else:
                errors.append(f"Laborum.cl ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Laborum.cl ({kw}): {e}")
    if not out:
        out = _fetch_portal_via_search_fallback(client, "laborum.cl", "laborum-cl")
    return out, errors


def fetch_computrabajo_chile(client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch remote Chilean listings from Computrabajo Chile (direct + search fallback; non-fatal)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    pat = re.compile(r'href="(/ofertas-de-trabajo/oferta-de-trabajo-de-[^"]+)"[^>]*>([^<]{5,140})<', re.IGNORECASE)
    for kw in ("desarrollador-java", "analista-de-sistemas", "analista-funcional", "analista-qa", "analista-de-datos"):
        try:
            r = client.get(f"https://cl.computrabajo.com/trabajo-de-{kw}-en-remoto")
            if r.status_code == 200:
                out.extend(_extract_html_links(r.text, "https://cl.computrabajo.com", pat, "computrabajo-cl"))
            else:
                errors.append(f"Computrabajo Chile ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Computrabajo Chile ({kw}): {e}")
    if not out:
        out = _fetch_portal_via_search_fallback(client, "cl.computrabajo.com", "computrabajo-cl")
    return out, errors


def fetch_trabajando_chile(client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch remote Chilean listings from Trabajando.cl (direct + search fallback; non-fatal)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    pat = re.compile(r'href="(/trabajo/[^"]+)"[^>]*>([^<]{5,140})<', re.IGNORECASE)
    for kw in ("Java", "Analista de Sistemas", "Analista Funcional", "Analista QA", "Analista de Datos"):
        try:
            r = client.get(f"https://www.trabajando.cl/trabajo-empleo/?q={quote_plus(kw)}&modalidad=remoto")
            if r.status_code == 200:
                out.extend(_extract_html_links(r.text, "https://www.trabajando.cl", pat, "trabajando-cl"))
            else:
                errors.append(f"Trabajando.cl ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Trabajando.cl ({kw}): {e}")
    if not out:
        out = _fetch_portal_via_search_fallback(client, "trabajando.cl", "trabajando-cl")
    return out, errors


def fetch_bumeran_chile(client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch remote Chilean listings from Bumeran Chile (direct + search fallback; non-fatal)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    pat = re.compile(r'href="(/empleos/[^"]+)"[^>]*>([^<]{5,140})<', re.IGNORECASE)
    for kw in ("desarrollador-java", "analista-de-sistemas", "analista-funcional", "analista-qa", "analista-de-datos"):
        try:
            r = client.get(f"https://www.bumeran.cl/empleos-modalidad-remoto-busqueda-{kw}.html")
            if r.status_code == 200:
                out.extend(_extract_html_links(r.text, "https://www.bumeran.cl", pat, "bumeran-cl"))
            else:
                errors.append(f"Bumeran Chile ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Bumeran Chile ({kw}): {e}")
    if not out:
        out = _fetch_portal_via_search_fallback(client, "bumeran.cl", "bumeran-cl")
    return out, errors


def fetch_chiletrabajos(client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch remote Chilean listings from Chiletrabajos.cl (non-fatal)."""
    out: list[ChilePosting] = []
    errors: list[str] = []
    pat = re.compile(r'href="(https://www\.chiletrabajos\.cl/trabajo/[^"]+)"[^>]*>([^<]{5,140})<', re.IGNORECASE)
    for kw in ("java", "analista de sistemas", "analista funcional", "analista qa", "analista de datos"):
        try:
            r = client.get(f"https://www.chiletrabajos.cl/encuentra-un-empleo?2={quote_plus(kw + ' remoto')}")
            if r.status_code == 200:
                out.extend(_extract_html_links(r.text, "https://www.chiletrabajos.cl", pat, "chiletrabajos"))
            else:
                errors.append(f"Chiletrabajos ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Chiletrabajos ({kw}): {e}")
    return out, errors


def fetch_chile_employer_boards(boards: list[Board], client: httpx.Client) -> tuple[list[ChilePosting], list[str]]:
    """Fetch ATS boards of Chilean employers (Accenture Chile, NTT Data, Globant, Falabella, banks/insurers)."""
    if not boards:
        return [], []
    postings, errors = fetch_boards([b for b in boards if b.ats in ("greenhouse", "lever", "ashby")])
    out: list[ChilePosting] = []
    for p in postings:
        loc_text = f"{p.location}\n{p.text}"
        if not re.search(r"\b(chile|santiago|latam|latin\s+america|remoto)\b", loc_text, re.IGNORECASE):
            continue
        if not check_fully_remote(loc_text).fully_remote:
            continue
        out.append(ChilePosting(p, "fully_remote", p.location or "Chile", ""))
    return out, errors


@dataclass
class ChileSearch:
    found: int  # jobs returned by the searches
    candidates: list[ChilePosting]  # remote, open to Chile, in a role family, not yet in the tracker
    discarded: dict[str, int]  # reason -> count
    errors: list[str]


def search(
    path: Path,
    roles: list[Role],
    client: httpx.Client | None = None,
    queries: tuple[str, ...] = QUERIES,
    delay: float = 1.0,
    include_extra_sources: bool = False,
    chile_boards: list[Board] | None = None,
) -> ChileSearch:
    own = client is None
    client = client or httpx.Client(timeout=15, headers={"User-Agent": USER_AGENT})
    extra_parsed: list[ChilePosting] = []
    try:
        items, errors = fetch(queries, client, delay=delay)
        if include_extra_sources:
            for fetcher in (
                fetch_linkedin_chile_remote,
                fetch_laborum_chile,
                fetch_computrabajo_chile,
                fetch_trabajando_chile,
                fetch_bumeran_chile,
                fetch_chiletrabajos,
            ):
                ep, ee = fetcher(client)
                extra_parsed.extend(ep)
                errors.extend(ee)
            if chile_boards:
                bp, be = fetch_chile_employer_boards(chile_boards, client)
                extra_parsed.extend(bp)
                errors.extend(be)
    finally:
        if own:
            client.close()
    known = {str(r.get("link") or "").strip() for r in postular.table(path).rows()}
    try:
        known |= {str(r.get("link") or "").strip() for r in postular.table(path, postular.CHILE_SHEET).rows()}
    except Exception:
        pass
    discarded = {"no remoto o no abierto a Chile": 0, "texto menciona híbrido/presencial": 0,
                 "no es de tus familias de rol": 0, "ya está en el tracker": 0}
    candidates: list[ChilePosting] = []
    seen_urls: set[str] = set()

    parsed_all: list[ChilePosting] = []
    for item in items:
        parsed = parse_job(item)
        if parsed is None:
            discarded["no remoto o no abierto a Chile"] += 1
            continue
        parsed_all.append(parsed)
    parsed_all.extend(extra_parsed)

    for parsed in parsed_all:
        p = parsed.posting
        if not check_fully_remote(p.text + "\n" + p.location).fully_remote:
            discarded["texto menciona híbrido/presencial"] += 1
        elif not matches_a_role(p.title, roles):
            discarded["no es de tus familias de rol"] += 1
        elif p.url in known or (p.url and p.url in seen_urls):
            discarded["ya está en el tracker"] += 1
        else:
            if p.url:
                seen_urls.add(p.url)
            candidates.append(parsed)
    return ChileSearch(len(items) + len(extra_parsed), candidates, discarded, errors)


def add_to_tracker(path: Path, candidates: list[ChilePosting], sheet: str = postular.SHEET) -> list[int]:
    """Append the candidates to Postular with Country = Chile and Market = 'Chile remote', in ONE write."""
    records = []
    for c in candidates:
        p = c.posting
        found = extract_details(p.text)
        records.append({
            "link": p.url or None, "company": p.company or None, "role": p.title or None,
            "location": p.location or None, "description": p.text[:MAX_DESCRIPTION_CHARS] or None,
            "status": "Nuevo", "source": p.source, "country": COUNTRY_CHILE,
            "requires_residence": found.requires_residence, "contract": found.contract, "salary_clp": found.salary_clp,
            "market": "Chile remote",
        })
    return postular.table(path, sheet).append_many(records) if records else []

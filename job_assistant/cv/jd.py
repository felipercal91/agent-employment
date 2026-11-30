"""Get a job description from a link the user listed: one read-only request per link.

ATS-hosted postings (Greenhouse, Lever, Ashby) are read through their public JSON APIs.
Wellfound, LinkedIn (public guest job view), and GetOnBoard are parsed for full description text,
workplace type (remote/hybrid/onsite), allowed remote region ("Hires remotely in" / "Remote only in"),
posted date, and closed status (HTTP 404/410 or "no longer accepting").
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx

from job_assistant.discovery.sources import USER_AGENT, html_to_text

MIN_DESCRIPTION_CHARS = 400
MIN_FULL_JD_CHARS = 800
BLOCKED_HOSTS = ("indeed.com", "glassdoor.")

_CLOSED_POSTING_RE = re.compile(
    r"(?:no\s+longer\s+accepting\s+applications|this\s+job\s+is\s+no\s+longer\s+available|"
    r"position\s+has\s+been\s+filled|job\s+posting\s+has\s+expired|closed-job__flavor--closed|"
    r"ya\s+no\s+se\s+aceptan\s+solicitudes|esta\s+oferta\s+ya\s+no\s+est[áa]\s+disponible|"
    r"este\s+empleo\s+ya\s+no\s+est[áa]\s+disponible|offre\s+n['’]est\s+plus\s+disponible)",
    re.IGNORECASE,
)


class JobDescriptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class JobDescription:
    text: str
    title: str = ""
    company: str = ""
    location: str = ""
    source: str = ""  # how it was obtained
    workplace_type: str = ""  # "remote" | "hybrid" | "onsite" | ""
    allowed_region: str = ""  # Wellfound "Hires remotely in ..." / "Remote only in ..."
    posted_at: str = ""       # ISO YYYY-MM-DD when available
    closed: bool = False


def is_closed_posting(text_or_html: str, status_code: int = 200) -> bool:
    """True when the HTTP response is 404/410 or the page says 'no longer accepting applications'."""
    if status_code in (404, 410):
        return True
    return bool(_CLOSED_POSTING_RE.search(text_or_html or ""))


def extract_wellfound_allowed_region(html_or_text: str) -> str:
    """Extract Wellfound's 'Hires remotely in' / 'Remote only in' field from HTML or plain text."""
    raw = html_or_text or ""
    # 1. Structured HTML block: <span>Hires remotely <!-- -->in</span><div>...<a>Region</a>...</div>
    m_html = re.search(
        r"(?:Hires\s+remotely(?:\s*<!--.*?-->\s*)?\s*in|Remote\s+only(?:\s*<!--.*?-->\s*)?\s*in)\s*</span>\s*<div[^>]*>(.*?)</div>\s*</div>",
        raw,
        re.S | re.I,
    )
    if m_html:
        links = [html_to_text(x).strip() for x in re.findall(r"<a[^>]*>(.*?)</a>", m_html.group(1), re.S | re.I)]
        links = [x for x in links if x]
        if links:
            return ", ".join(links)
        cleaned = html_to_text(m_html.group(1)).strip()
        if cleaned:
            return cleaned

    # 2. Plain text / stripped HTML fallback (including concatenated "Hires remotely inNew York City")
    plain = html_to_text(raw) if "<" in raw else raw
    m_txt = re.search(
        r"(?:Hires\s+remotely\s*(?:<!--.*?-->\s*)?in|Remote\s+only\s*(?:<!--.*?-->\s*)?in)\s*:?\s*([^\n.|]{2,120})",
        plain,
        re.I,
    )
    if m_txt:
        val = m_txt.group(1).strip()
        # Trim trailing sections like "Remote Work Policy", "Location", "Job Type"
        val = re.split(r"\s*(?:Remote\s+Work\s+Policy|Location\b|Job\s+Type|Visa\s+Sponsorship|Preferred\s+Timezones)", val, flags=re.I)[0].strip(" ,;-.")
        if val:
            return val
    return ""


def parse_workplace_type(text_or_html: str, location: str = "") -> str:
    """Parse LinkedIn / GetOnBoard / generic workplace type into 'remote', 'hybrid', or 'onsite'."""
    blob = f"{location}\n{text_or_html[:4000] if text_or_html else ''}"
    # Check explicit hybrid markers first
    if re.search(
        r"\b(?:hybrid|hybride|h[íi]brid[oa]|hybrid_remote|2\s+days\s+in\s+office|3\s+days\s+in\s+office|"
        r"t[ée]l[ée]travail\s+possible\s*\(hybride\)|modalidad\s+h[íi]brida|trabajo\s+h[íi]brido)\b",
        blob,
        re.I,
    ):
        if not re.search(r"\b100%\s+remote\s+option\b", blob, re.I):
            return "hybrid"
    # Check explicit onsite markers
    if re.search(
        r"\b(?:on[- ]?site|in[- ]?office|presencial|no_remote|work\s+on\s+site\s+in\s+the\s+specified\s+location|"
        r"trabalho\s+presencial|modalidad\s+presencial)\b",
        blob,
        re.I,
    ):
        if not re.search(r"\b(?:100%\s+remote|fully\s+remote|100%\s+remoto|totalmente\s+remoto)\b", blob, re.I):
            return "onsite"
    # Check remote markers
    if re.search(
        r"\b(?:100%\s+remote|fully\s+remote|fully_remote|remote_local|100%\s+remoto|totalmente\s+remoto|"
        r"telecommute|t[ée]l[ée]travail|remote|remoto)\b",
        blob,
        re.I,
    ):
        return "remote"
    return ""


def parse_relative_posted_date(raw: str, ref_date: date | None = None) -> str:
    """Parse ISO date or relative strings ('3 days ago', '2 weeks ago', '1 month ago') into YYYY-MM-DD."""
    if not raw:
        return ""
    m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", raw)
    if m_iso:
        return m_iso.group(1)
    today = ref_date or date.today()
    m_rel = re.search(r"(\d+)\s+(hour|day|week|month|year|hora|d[íi]a|semana|mes|a[ñn]o)s?\b", raw, re.I)
    if not m_rel:
        if re.search(r"\b(?:just\s+now|today|hoy)\b", raw, re.I):
            return today.isoformat()
        if re.search(r"\b(?:yesterday|ayer)\b", raw, re.I):
            return (today - timedelta(days=1)).isoformat()
        return ""
    n = int(m_rel.group(1))
    unit = m_rel.group(2).lower()
    if unit.startswith(("hour", "hora")):
        return today.isoformat()
    if unit.startswith(("day", "dia", "día")):
        return (today - timedelta(days=n)).isoformat()
    if unit.startswith(("week", "semana")):
        return (today - timedelta(days=n * 7)).isoformat()
    if unit.startswith(("month", "mes")):
        return (today - timedelta(days=n * 30)).isoformat()
    if unit.startswith(("year", "año", "ano")):
        return (today - timedelta(days=n * 365)).isoformat()
    return ""


def _greenhouse(url: str, client: httpx.Client) -> JobDescription | None:
    parts = urlsplit(url)
    m = re.search(r"greenhouse\.io/([^/]+)/jobs/(\d+)", parts.netloc + parts.path)
    if not m:
        return None
    r = client.get(f"https://boards-api.greenhouse.io/v1/boards/{m.group(1)}/jobs/{m.group(2)}")
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (posting closed).")
    r.raise_for_status()
    j = r.json()
    text = html_to_text(j.get("content", ""))
    if is_closed_posting(text):
        raise JobDescriptionError("Posting is closed (no longer accepting applications).")
    loc = (j.get("location") or {}).get("name", "")
    return JobDescription(
        text=text,
        title=j.get("title", ""),
        location=loc,
        source="greenhouse api",
        workplace_type=parse_workplace_type(text, loc),
        posted_at=str(j.get("updated_at") or "")[:10],
    )


def _lever(url: str, client: httpx.Client) -> JobDescription | None:
    m = re.search(r"jobs\.lever\.co/([^/]+)/([0-9a-f-]{36})", url)
    if not m:
        return None
    r = client.get(f"https://api.lever.co/v0/postings/{m.group(1)}/{m.group(2)}?mode=json")
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (posting closed).")
    r.raise_for_status()
    j = r.json()
    sections = [f"{s.get('text', '')}\n{html_to_text(s.get('content', ''))}" for s in j.get("lists", [])]
    text = "\n\n".join(p for p in [j.get("descriptionPlain", ""), *sections, j.get("additionalPlain", "")] if p)
    if is_closed_posting(text):
        raise JobDescriptionError("Posting is closed (no longer accepting applications).")
    loc = (j.get("categories") or {}).get("location", "")
    wp = str(j.get("workplaceType") or "").lower()
    if wp not in ("remote", "hybrid", "onsite"):
        wp = parse_workplace_type(text, loc)
    return JobDescription(
        text=text,
        title=j.get("text", ""),
        location=loc,
        source="lever api",
        workplace_type=wp,
    )


def _ashby(url: str, client: httpx.Client) -> JobDescription | None:
    m = re.search(r"jobs\.ashbyhq\.com/([^/]+)/([0-9a-f-]{36})", url)
    if not m:
        return None
    r = client.get(f"https://api.ashbyhq.com/posting-api/job-board/{m.group(1)}")
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (posting closed).")
    r.raise_for_status()
    for j in r.json().get("jobs", []):
        if m.group(2) in (j.get("jobUrl") or "") or j.get("id") == m.group(2):
            text = j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml", ""))
            loc = j.get("location", "")
            is_rem = j.get("isRemote")
            wp = "remote" if is_rem is True else parse_workplace_type(text, loc)
            return JobDescription(
                text=text,
                title=j.get("title", ""),
                location=loc,
                source="ashby api",
                workplace_type=wp,
                posted_at=str(j.get("publishedAt") or "")[:10],
            )
    raise JobDescriptionError("Posting not found on the Ashby board (closed?).")


def _json_ld(page: str) -> JobDescription | None:
    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', page, re.S | re.I):
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                org = item.get("hiringOrganization") or {}
                raw_loc = item.get("jobLocation") or {}
                locs = raw_loc if isinstance(raw_loc, list) else [raw_loc]
                loc_parts: list[str] = []
                for loc_obj in locs:
                    if not isinstance(loc_obj, dict):
                        continue
                    addr = loc_obj.get("address") or {}
                    if isinstance(addr, dict):
                        piece = ", ".join(
                            str(x) for x in [
                                addr.get("addressLocality", ""),
                                addr.get("addressRegion", ""),
                                addr.get("addressCountry", ""),
                            ]
                            if x
                        )
                        if piece and piece not in loc_parts:
                            loc_parts.append(piece)
                loc_str = "; ".join(loc_parts)
                # Flatten single-country suffix when only locality + region are needed for standard schema.org tests
                if len(loc_parts) == 1 and isinstance(locs[0], dict):
                    addr0 = locs[0].get("address") or {}
                    if isinstance(addr0, dict) and addr0.get("addressLocality") and addr0.get("addressRegion") and not addr0.get("addressCountry"):
                        loc_str = f"{addr0['addressLocality']}, {addr0['addressRegion']}"
                desc = html_to_text(item.get("description", ""))
                loc_type = str(item.get("jobLocationType") or "")
                wp = "remote" if "TELECOMMUTE" in loc_type.upper() else parse_workplace_type(desc, loc_str)
                app_req = item.get("applicantLocationRequirements")
                allowed_reg = ""
                if isinstance(app_req, dict):
                    allowed_reg = str(app_req.get("name") or "")
                elif isinstance(app_req, list):
                    allowed_reg = ", ".join(str(x.get("name") or "") for x in app_req if isinstance(x, dict) and x.get("name"))
                return JobDescription(
                    text=desc,
                    title=str(item.get("title") or ""),
                    company=org.get("name", "") if isinstance(org, dict) else "",
                    location=loc_str,
                    source="page (schema.org JobPosting)",
                    workplace_type=wp,
                    allowed_region=allowed_reg,
                    posted_at=str(item.get("datePosted") or "")[:10],
                )
    return None


def _page_text(page: str) -> str:
    page = re.sub(r"<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
    return html_to_text(page)


def _linkedin(url: str, client: httpx.Client) -> JobDescription | None:
    import time

    host = urlsplit(url).netloc.lower()
    if "linkedin.com" not in host:
        return None
    m_id = re.search(r"(?:view/[^/?#]*?-|view/|jobPosting/|currentJobId=)(\d{5,})", url)
    target_url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m_id.group(1)}" if m_id else url
    r = client.get(target_url)
    for wait_s in (1.8, 3.5):
        if r.status_code != 429:
            break
        time.sleep(wait_s)
        r = client.get(target_url)
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (LinkedIn posting closed).")
    r.raise_for_status()
    html = r.text
    if is_closed_posting(html, r.status_code):
        raise JobDescriptionError("LinkedIn posting is closed (no longer accepting applications).")

    m_desc = re.search(
        r'<div[^>]+class="[^"]*(?:show-more-less-html__markup|description__text)[^"]*"[^>]*>(.*?)</div>',
        html,
        re.S | re.I,
    )
    text = html_to_text(m_desc.group(1)).strip() if m_desc else ""
    if not text:
        ld = _json_ld(html)
        if ld and ld.text:
            text = ld.text
        else:
            text = _page_text(html)

    m_title = re.search(r'<h2[^>]+class="[^"]*top-card-layout__title[^"]*"[^>]*>(.*?)</h2>', html, re.S | re.I)
    title = html_to_text(m_title.group(1)).strip() if m_title else ""

    m_comp = re.search(r'<a[^>]+class="[^"]*topcard__org-name-link[^"]*"[^>]*>(.*?)</a>', html, re.S | re.I)
    if not m_comp:
        m_comp = re.search(r'<span[^>]+class="[^"]*topcard__flavor[^"]*"[^>]*>(.*?)</span>', html, re.S | re.I)
    company = html_to_text(m_comp.group(1)).strip() if m_comp else ""

    m_loc = re.search(r'<span[^>]+class="[^"]*topcard__flavor--bullet[^"]*"[^>]*>(.*?)</span>', html, re.S | re.I)
    location = html_to_text(m_loc.group(1)).strip() if m_loc else ""

    m_time = re.search(r'<time[^>]+datetime="(\d{4}-\d{2}-\d{2})"', html, re.I)
    if m_time:
        posted_at = m_time.group(1)
    else:
        m_ago = re.search(r'posted-time-ago__text[^>]*>(.*?)<', html, re.S | re.I)
        posted_at = parse_relative_posted_date(html_to_text(m_ago.group(1))) if m_ago else ""

    wp = parse_workplace_type(f"{title}\n{location}\n{text}\n{html[:4000]}", location)
    return JobDescription(
        text=text,
        title=title,
        company=company,
        location=location,
        source="linkedin guest api",
        workplace_type=wp,
        posted_at=posted_at,
    )


def _wellfound(url: str, client: httpx.Client) -> JobDescription | None:
    host = urlsplit(url).netloc.lower()
    if "wellfound.com" not in host and "angel.co" not in host:
        return None
    r = client.get(url)
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (Wellfound posting closed).")
    r.raise_for_status()
    html = r.text
    if is_closed_posting(html, r.status_code):
        raise JobDescriptionError("Wellfound posting is closed (no longer accepting applications).")

    allowed_region = extract_wellfound_allowed_region(html)
    ld = _json_ld(html)
    text = ld.text if (ld and ld.text) else _page_text(html)
    title = ld.title if ld else ""
    company = ld.company if ld else ""
    location = ld.location if ld else ""
    posted_at = ld.posted_at if ld else ""
    if not allowed_region and ld and ld.allowed_region:
        allowed_region = ld.allowed_region
    if not allowed_region and location:
        allowed_region = location

    # If description begins with explicit 'Location: <State/City>', include it in allowed_region
    m_inline_loc = re.search(r"\bLocation\s*:\s*([^\n]{3,80})", text)
    if m_inline_loc:
        inline_loc = re.split(r"(?:Key\s+Responsibilities|Responsibilities|About|Job\s+Description|Requirements)", m_inline_loc.group(1))[0].strip()
        if inline_loc and inline_loc.lower() not in (allowed_region or "").lower():
            allowed_region = f"{allowed_region}; {inline_loc}".strip("; ")

    wp = parse_workplace_type(text, allowed_region or location) or (ld.workplace_type if ld else "remote")
    return JobDescription(
        text=text,
        title=title,
        company=company,
        location=allowed_region or location,
        source="wellfound page",
        workplace_type=wp,
        allowed_region=allowed_region,
        posted_at=posted_at,
    )


def _getonboard(url: str, client: httpx.Client) -> JobDescription | None:
    host = urlsplit(url).netloc.lower()
    if "getonbrd.com" not in host and "getonboard." not in host:
        return None
    r = client.get(url)
    if r.status_code in (404, 410):
        raise JobDescriptionError(f"The page answered HTTP {r.status_code} (GetOnBoard posting closed).")
    r.raise_for_status()
    html = r.text
    if is_closed_posting(html, r.status_code):
        raise JobDescriptionError("GetOnBoard posting is closed (no longer accepting applications).")

    ld = _json_ld(html)
    page_txt = _page_text(html)
    text = ld.text if (ld and len(ld.text) >= len(page_txt) // 2 and len(ld.text) >= 400) else page_txt
    title = ld.title if ld else ""
    company = ld.company if ld else ""
    location = ld.location if ld else ""
    posted_at = ld.posted_at if ld else ""
    wp = parse_workplace_type(f"{location}\n{text}", location)
    return JobDescription(
        text=text,
        title=title,
        company=company,
        location=location,
        source="getonboard page",
        workplace_type=wp,
        posted_at=posted_at,
    )


def fetch_job_description(url: str, client: httpx.Client | None = None) -> JobDescription:
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise JobDescriptionError("Not a link (must start with http:// or https://).")
    host = urlsplit(url).netloc.lower()
    if any(b in host for b in BLOCKED_HOSTS):
        raise JobDescriptionError(
            f"{host} does not allow automated reading: paste the description in the sheet."
        )
    own = client is None
    client = client or httpx.Client(timeout=25, follow_redirects=True, headers={"User-Agent": USER_AGENT})
    try:
        for reader in (_greenhouse, _lever, _ashby, _linkedin, _wellfound, _getonboard):
            jd = reader(url, client)
            if jd:
                break
        else:
            # Greenhouse-hosted posting embedded on a company site (?gh_jid=...)
            gh = parse_qs(urlsplit(url).query).get("gh_jid")
            r = client.get(url)
            if r.status_code in (404, 410):
                raise JobDescriptionError(f"The page answered HTTP {r.status_code} (posting closed).")
            r.raise_for_status()
            if is_closed_posting(r.text, r.status_code):
                raise JobDescriptionError("Posting is closed (no longer accepting applications).")
            jd = _json_ld(r.text) or JobDescription(text=_page_text(r.text), source="page text")
            if gh and len(jd.text) < MIN_DESCRIPTION_CHARS:
                raise JobDescriptionError("Could not read the embedded posting: paste the description.")
    except httpx.HTTPStatusError as e:
        raise JobDescriptionError(f"The page answered HTTP {e.response.status_code}.") from e
    except httpx.HTTPError as e:
        raise JobDescriptionError(f"Could not reach the page ({type(e).__name__}).") from e
    finally:
        if own:
            client.close()
    if len(jd.text) < MIN_DESCRIPTION_CHARS:
        raise JobDescriptionError("The page did not contain a readable job description.")
    return jd

"""Remote Global search track: fetches remote-eligible Java/Backend/Support roles across
remote job boards, LATAM-friendly platforms, and remote-first ATS boards (Greenhouse, Lever,
Ashby, Workable), filters by Canada/LATAM/Worldwide/EOR eligibility, converts salaries to CAD,
ranks before capping, and logs to the 'Postular Remoto' sheet.
"""

from __future__ import annotations

import logging
import re
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

from job_assistant.cv import postular
from job_assistant.cv.roles import Role, match_role
from job_assistant.discovery import chile
from job_assistant.discovery.sources import (
    USER_AGENT,
    Board,
    Posting,
    fetch_boards,
    html_to_text,
)
from job_assistant.profile.candidate import CandidateProfile
from job_assistant.scoring.fit import score_fit, score_role_fit
from job_assistant.tracker.excel import normalize_company
from job_assistant.tracker.workbook import as_date

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "remote_global.toml"
DEFAULT_FX_TO_CAD: dict[str, float] = {"CAD": 1.0, "USD": 1.38, "EUR": 1.48, "GBP": 1.74}
DEFAULT_FLOOR_CAD = 85_000
DEFAULT_ASK_USD = "$70,000–$75,000 USD/yr"
DEFAULT_TOP_REMOTE = 5
MAX_DESCRIPTION_CHARS = 30000

# --- Eligibility patterns ---
_DISQUALIFY_US_RE = re.compile(
    r"\b(?:u\.?s\.?\s+citizenship|us\s+citizen|u\.?s\.?\s+work\s+authorization|"
    r"authorized\s+to\s+work\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"work\s+authorization\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"green\s+card|must\s+reside\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"must\s+be\s+(?:located|based)\s+in\s+the\s+(?:u\.?s\.?|united\s+states)|"
    r"based\s+in\s+the\s+(?:u\.?s\.?|united\s+states)\s+only|"
    r"work\s+on\s+site\s+in\s+the\s+specified\s+location|"
    r"(?:u\.?s\.?|united\s+states)\s+only|us[- ]only|w-?2\s+only)\b",
    re.IGNORECASE,
)
_DISQUALIFY_EU_UK_RE = re.compile(
    r"\b(?:eu\s+work\s+permit|european\s+union\s+work\s+permit|eu\s+residen(?:cy|t)|"
    r"residen(?:cy|t)\s+in\s+(?:the\s+)?(?:eu|europe|spain|espa[ñn]a|france)|"
    r"must\s+reside\s+in\s+(?:the\s+)?(?:eu|europe|uk|spain|espa[ñn]a|france)|"
    r"right\s+to\s+work\s+in\s+(?:the\s+)?(?:eu|uk|spain|espa[ñn]a|france)|eu\s+citizens?\s+only|"
    r"(?:eu|emea|europe|uk|spain|espa[ñn]a|france)\s+only|permiso\s+de\s+trabajo\s+en\s+(?:espa[ñn]a|la\s+ue)|"
    r"t[ée]l[ée]travail\s+possible\s*\(hybride\)|tickets\s+restaurant|mutuelle\s+haut\s+de\s+gamme|"
    r"join\s+our\s+team\s+in\s+madrid|ubicaci[óo]n:\s*madrid|trabajo\s+h[íi]brido|montpellier|occitanie)\b",
    re.IGNORECASE,
)
_DISQUALIFY_PORTUGUESE_BRAZIL_RE = re.compile(
    r"\b(?:brazil|brasil|curitiba|s[ãa]o\s+paulo|campinas|rio\s+de\s+janeiro|belo\s+horizonte|"
    r"portuguese|portugu[êe]s|desenvolvedor(?:a|es)?|trabalho\s+presencial|vale-alimenta[çc][ãa]o|"
    r"plano\s+de\s+sa[úu]de|obrigat[óo]rio)\b",
    re.IGNORECASE,
)
# Restricted exclusively to a single country the candidate cannot work from.
_DISQUALIFY_SINGLE_COUNTRY_RE = re.compile(
    r"\b(?:(?:mexico|m[ée]xico|colombia|argentina|brazil|brasil|peru|per[úu]|india|australia|"
    r"germany|france|poland|portugal|ireland)\s+only|"
    r"must\s+reside\s+in\s+(?:mexico|m[ée]xico|colombia|argentina|brazil|brasil|peru|per[úu]|india|australia)|"
    r"solo\s+(?:en\s+)?(?:m[ée]xico|colombia|argentina|espa[ñn]a))\b",
    re.IGNORECASE,
)
_DISQUALIFY_CLEARANCE_RE = re.compile(
    r"\b(?:security\s+clearance|secret\s+clearance|minimum\s+clearance\s+required|"
    r"must\s+have\s+secret\s+clearance|department\s+of\s+state|bureau\s+of\s+diplomatic\s+security|"
    r"top\s+secret|reliability\s+status|reliability\s+clearance|cbc\s+bilingual)\b",
    re.IGNORECASE,
)
# Non-Canadian timezones > 4 hours outside UTC-3..UTC-8 (i.e. UTC+2..UTC+12, CET/CEST/IST/AEST/JST/SGT/APAC/EMEA-only)
_NON_CA_TZ_RE = re.compile(
    r"\b(?:cet|cest|ist|aest|aed?t|jst|sgt|hkt|apac\s+only|emea\s+only|"
    r"utc\s*\+\s*(?:[2-9]|1[0-2])\b|gmt\s*\+\s*(?:[2-9]|1[0-2])\b)\b",
    re.IGNORECASE,
)
_TZ_OVERLAP_CONTEXT_RE = re.compile(
    r"\b(?:overlap|working\s+hours|core\s+hours|timezone|time\s+zone|must\s+work|based\s+in)\b",
    re.IGNORECASE,
)

_EOR_RE = re.compile(r"\b(?:deel|remote\.com|oyster(?:\s+hr)?|eor|employer\s+of\s+record|papaya\s+global|multiplier)\b", re.IGNORECASE)
_CONTRACTOR_RE = re.compile(r"\b(?:contract(?:or)?|b2b|freelance|hourly|independent\s+contractor|1099)\b", re.IGNORECASE)

_ELIGIBLE_CANADA_RE = re.compile(
    r"\b(?:remote\s*[-–—,/]?\s*(?:in\s+)?canada|canada\s*[-–—,/]?\s*remote|"
    r"north\s+america(?:\s+including\s+canada)?|canada\s*(?:&|and|/|,)\s*(?:us|usa|united\s+states)|"
    r"(?:us|usa|united\s+states)\s*(?:&|and|/|,)\s*canada|toronto|ontario|canada)\b",
    re.IGNORECASE,
)
_ELIGIBLE_AMERICAS_LATAM_RE = re.compile(
    r"\b(?:americas|latam|latin\s+america|south\s+america|central\s+america|chile|"
    r"mexico|m[ée]xico|colombia|argentina|western\s+hemisphere|nearshore)\b",
    re.IGNORECASE,
)
_ELIGIBLE_SPAIN_RE = re.compile(r"\b(?:spain|espa[ñn]a)\b", re.IGNORECASE)
_US_MENTION_RE = re.compile(
    r"\b(?:united\s+states|\busa\b|u\.s\.a\.|remote\s*[-–—,/]?\s*us\b|\bus\s+remote\b|north\s+america)\b",
    re.IGNORECASE,
)
_LATAM_NEARSHORE_COMPANIES_RE = re.compile(
    r"\b(?:bairesdev|globant|encora|endava|softtek|applaudo|wizeline|nearsure)\b",
    re.IGNORECASE,
)
_ELIGIBLE_WORLDWIDE_RE = re.compile(
    r"\b(?:worldwide|everywhere|anywhere\s+globally|anywhere\s+in\s+the\s+world|work\s+from\s+any\s+country|"
    r"global(?:ly)?\s+remote|remote\s+global|any\s+location|no\s+location\s+restrictions?|"
    r"anywhere(?!\s+in\s+(?:the\s+)?[A-Za-zÀ-ÿ]))\b",
    re.IGNORECASE,
)

# Soft-penalty skills (lower score, NEVER drop).
SOFT_PENALTY_SKILLS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Angular", re.compile(r"\bangular\b", re.IGNORECASE)),
    ("React", re.compile(r"\breact(?:\.js|js)?\b", re.IGNORECASE)),
    ("Kubernetes", re.compile(r"\b(?:kubernetes|k8s)\b", re.IGNORECASE)),
    ("Splunk", re.compile(r"\bsplunk\b", re.IGNORECASE)),
    ("Dynatrace", re.compile(r"\bdynatrace\b", re.IGNORECASE)),
    ("Guidewire", re.compile(r"\bguidewire\b", re.IGNORECASE)),
)
SOFT_PENALTY_PER_SKILL = 4
SOFT_PENALTY_MAX = 16

# Currency + salary regexes
_HOURLY_RE = re.compile(
    r"(?:(CAD|USD|EUR|GBP|CA\$|US\$|€|£|\$)\s*)?(\d{2,3}(?:\.\d{1,2})?)\s*"
    r"(?:[-–—to]+\s*(?:(?:CAD|USD|EUR|GBP|CA\$|US\$|€|£|\$)\s*)?(\d{2,3}(?:\.\d{1,2})?))?\s*"
    r"(?:(CAD|USD|EUR|GBP)\s*)?(?:/\s*(?:hr|hour)|per\s+hour|an\s+hour|hourly)",
    re.IGNORECASE,
)
_ANNUAL_RANGE_RE = re.compile(
    r"(?:(CAD|USD|EUR|GBP|CA\$|US\$|€|£|\$)\s*)(\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])\s*"
    r"(?:[-–—]|to)\s*(?:(?:CAD|USD|EUR|GBP|CA\$|US\$|€|£|\$)\s*)?"
    r"(\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])(?:\s*(CAD|USD|EUR|GBP))?",
    re.IGNORECASE,
)
_ANNUAL_SINGLE_RE = re.compile(
    r"(?:(CAD|USD|EUR|GBP|CA\$|US\$|€|£|\$)\s*)(\d{2,3}(?:,\d{3})+|\d{2,3}\s*[kK])\s*"
    r"(?:(CAD|USD|EUR|GBP)\s*)?(?:a\s+year|per\s+year|/\s*(?:yr|year)|annually|base)",
    re.IGNORECASE,
)


@dataclass
class RemoteGlobalConfig:
    daily_cap: int = DEFAULT_TOP_REMOTE
    floor_cad: int = DEFAULT_FLOOR_CAD
    default_ask_usd: str = DEFAULT_ASK_USD
    max_age_days: int = 14
    fx_fallback: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FX_TO_CAD))
    remote_boards: list[Board] = field(default_factory=list)
    canada_staffing_boards: list[Board] = field(default_factory=list)
    chile_boards: list[Board] = field(default_factory=list)
    linkedin_locations: list[str] = field(default_factory=lambda: ["Canada", "Worldwide", "Latin America"])
    linkedin_keywords: list[str] = field(default_factory=lambda: [
        "Java Developer", "Senior Java Engineer", "Backend Engineer Java",
        "Spring Boot", "Java Application Support", "Production Support Java Oracle", "Guidewire",
    ])


def load_remote_config(data_dir: Path) -> RemoteGlobalConfig:
    path = data_dir / CONFIG_FILENAME
    if not path.is_file():
        return RemoteGlobalConfig()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    settings = raw.get("settings", {})
    fx = {k.upper(): float(v) for k, v in raw.get("fx_fallback", DEFAULT_FX_TO_CAD).items()}
    li = raw.get("linkedin_remote", {})
    return RemoteGlobalConfig(
        daily_cap=int(settings.get("daily_cap", DEFAULT_TOP_REMOTE)),
        floor_cad=int(settings.get("floor_cad", DEFAULT_FLOOR_CAD)),
        default_ask_usd=str(settings.get("default_ask_usd", DEFAULT_ASK_USD)),
        max_age_days=int(settings.get("max_age_days", 14)),
        fx_fallback={**DEFAULT_FX_TO_CAD, **fx},
        remote_boards=[Board(b["company"], b["ats"].lower(), b["token"]) for b in raw.get("remote_boards", [])],
        canada_staffing_boards=[
            Board(b["company"], b["ats"].lower(), b["token"]) for b in raw.get("canada_staffing_boards", [])
        ],
        chile_boards=[
            Board(b["company"], b["ats"].lower(), b["token"]) for b in raw.get("chile_boards", [])
        ],
        linkedin_locations=list(li.get("locations", ["Canada", "Worldwide", "Latin America"])),
        linkedin_keywords=list(li.get("keywords", RemoteGlobalConfig().linkedin_keywords)),
    )


def linkedin_remote_search_urls(config: RemoteGlobalConfig) -> list[tuple[str, str, str]]:
    """Return list of (location, keyword, linkedin_url) with Remote filter (f_WT=2) and 14d window."""
    out: list[tuple[str, str, str]] = []
    for loc in config.linkedin_locations:
        for kw in config.linkedin_keywords:
            url = (
                "https://www.linkedin.com/jobs/search/"
                f"?keywords={quote_plus(kw)}&location={quote_plus(loc)}&f_WT=2&f_TPR=r1209600"
            )
            out.append((loc, kw, url))
    return out


# --- FX conversion & salary parsing ---

def fetch_fx_rates_to_cad(
    fallback: dict[str, float] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, float]:
    """Fetch daily FX rates to CAD (USD, EUR, GBP -> CAD). Never raises; falls back safely."""
    rates = dict(DEFAULT_FX_TO_CAD)
    if fallback:
        rates.update({k.upper(): float(v) for k, v in fallback.items()})
    own = client is None
    client = client or httpx.Client(timeout=8, headers={"User-Agent": USER_AGENT})
    try:
        r = client.get("https://open.er-api.com/v6/latest/CAD")
        if r.status_code == 200:
            cad_based = (r.json().get("rates") or {})
            for cur in ("USD", "EUR", "GBP"):
                val = cad_based.get(cur)
                if val and float(val) > 0:
                    rates[cur] = round(1.0 / float(val), 4)
    except Exception as e:
        logger.warning("FX rate lookup failed, using fallback rates: %s", e)
    finally:
        if own:
            client.close()
    return rates


def convert_to_cad(amount: float, currency: str, rates: dict[str, float] | None = None) -> int:
    fx = rates or DEFAULT_FX_TO_CAD
    cur = currency.strip().upper()
    rate = fx.get(cur, fx.get("USD", 1.38))
    return int(round(amount * rate))


def _norm_currency(prefix: str | None, suffix: str | None, blob: str) -> str:
    for tok in (suffix, prefix):
        if not tok:
            continue
        t = tok.strip().upper()
        if t in ("CAD", "CA$"):
            return "CAD"
        if t in ("USD", "US$"):
            return "USD"
        if t in ("EUR", "€"):
            return "EUR"
        if t in ("GBP", "£"):
            return "GBP"
    if re.search(r"\bCAD\b|CA\$", blob, re.IGNORECASE):
        return "CAD"
    if re.search(r"\bEUR\b|€", blob):
        return "EUR"
    if re.search(r"\bGBP\b|£", blob):
        return "GBP"
    return "USD"


def _to_annual_int(raw: str) -> int:
    s = raw.strip().lower().replace(",", "").replace(" ", "")
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000)
    return int(float(s))


@dataclass(frozen=True)
class RemoteSalaryInfo:
    display: str
    currency: str
    cad_low: int | None
    cad_high: int | None
    suggested_ask: str
    below_floor: bool
    is_hourly_or_contractor: bool
    needs_review: bool

    @property
    def column_value(self) -> str:
        return f"{self.display} (ask: {self.suggested_ask})"


def parse_remote_salary(
    text: str,
    rates: dict[str, float] | None = None,
    floor_cad: int = DEFAULT_FLOOR_CAD,
    employment_type: str = "employee",
    default_ask_usd: str = DEFAULT_ASK_USD,
) -> RemoteSalaryInfo:
    """Parse salary in CAD/USD/EUR/GBP, convert to CAD equivalent, compute midpoint ask.

    Hourly or contractor rates always set needs_review=True (Estado = "Revisar").
    """
    blob = text or ""
    fx = rates or DEFAULT_FX_TO_CAD
    is_contractor = employment_type.lower() in ("contractor", "eor") or bool(_CONTRACTOR_RE.search(blob))

    m_hr = _HOURLY_RE.search(blob)
    if m_hr:
        cur = _norm_currency(m_hr.group(1), m_hr.group(4), blob)
        display = re.sub(r"\s+", " ", m_hr.group(0)).strip()
        return RemoteSalaryInfo(
            display=display,
            currency=cur,
            cad_low=None,
            cad_high=None,
            suggested_ask=display,
            below_floor=False,
            is_hourly_or_contractor=True,
            needs_review=True,
        )

    for m in _ANNUAL_RANGE_RE.finditer(blob):
        low = _to_annual_int(m.group(2))
        high = _to_annual_int(m.group(3))
        if low > high:
            low, high = high, low
        if 25_000 <= low <= 400_000 and 25_000 <= high <= 500_000:
            cur = _norm_currency(m.group(1), m.group(4), blob)
            cad_low = convert_to_cad(low, cur, fx)
            cad_high = convert_to_cad(high, cur, fx)
            below = cad_high < floor_cad
            mid_orig = (low + high) // 2
            # Never suggest above posted upper bound
            ask_orig = min(high, mid_orig)
            display = f"${low:,}–${high:,} {cur}"
            if cur != "CAD":
                display += f" (~${cad_low:,}–${cad_high:,} CAD)"
            return RemoteSalaryInfo(
                display=display,
                currency=cur,
                cad_low=cad_low,
                cad_high=cad_high,
                suggested_ask=f"${ask_orig:,} {cur}",
                below_floor=below,
                is_hourly_or_contractor=is_contractor,
                needs_review=below or is_contractor,
            )

    for m in _ANNUAL_SINGLE_RE.finditer(blob):
        val = _to_annual_int(m.group(2))
        if 25_000 <= val <= 400_000:
            cur = _norm_currency(m.group(1), m.group(3), blob)
            cad_val = convert_to_cad(val, cur, fx)
            below = cad_val < floor_cad
            display = f"${val:,} {cur}"
            if cur != "CAD":
                display += f" (~${cad_val:,} CAD)"
            return RemoteSalaryInfo(
                display=display,
                currency=cur,
                cad_low=cad_val,
                cad_high=cad_val,
                suggested_ask=f"${val:,} {cur}",
                below_floor=below,
                is_hourly_or_contractor=is_contractor,
                needs_review=below or is_contractor,
            )

    return RemoteSalaryInfo(
        display="Not posted",
        currency="USD",
        cad_low=None,
        cad_high=None,
        suggested_ask=default_ask_usd,
        below_floor=False,
        is_hourly_or_contractor=is_contractor,
        needs_review=is_contractor,
    )


# --- Location eligibility ---

@dataclass(frozen=True)
class RemoteEligibility:
    eligible: bool
    region_allowed: str
    employment_type: str  # "employee" | "contractor" | "EOR"
    reason: str
    market: str = "Global"  # "Canada" | "Chile remote" | "USA remote" | "LATAM" | "Global"
    low_priority: bool = False


_US_STATE_OR_CITY_ONLY_RE = re.compile(
    r"\b(?:new\s+york(?:\s+city)?|nyc|california|texas|florida|illinois|chicago|atlanta|austin|"
    r"san\s+francisco|seattle|boston|arlington|los\s+angeles|denver|dallas|houston|miami|"
    r"philadelphia|phoenix|charlotte|minneapolis|detroit|salt\s+lake\s+city|raleigh|nashville|"
    r"portland|san\s+diego|san\s+jose|new\s+jersey|pennsylvania|ohio|michigan|north\s+carolina|"
    r"virginia|maryland|massachusetts|washington,?\s*d\.?c\.?|colorado|arizona|minnesota|wisconsin|"
    r"indiana|missouri|tennessee|oregon|connecticut|utah|nevada)\b"
    r"|,\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)\b",
    re.IGNORECASE,
)
_SINGLE_NON_CA_COUNTRY_LOC_RE = re.compile(
    r"\b(?:mexico|m[ée]xico|colombia|bogot[áa]|medell[íi]n|argentina|buenos\s+aires|peru|per[úu]|lima|"
    r"brazil|brasil|s[ãa]o\s+paulo|curitiba|campinas|costa\s+rica|uruguay|georgia|tbilisi|kutaisi|batumi|"
    r"india|bangalore|hyderabad|pune|mumbai|kolkata|chennai|united\s+kingdom|\buk\b|england|poland|germany|"
    r"france|paris|montpellier|portugal|romania|spain|espa[ñn]a|madrid|barcelona|bilbao|philippines|"
    r"vietnam|nigeria|australia|singapore|hong\s+kong|ireland|netherlands|italy|turkey|ukraine|egypt|"
    r"south\s+africa|puerto\s+rico)\b",
    re.IGNORECASE,
)
_SINGLE_COUNTRY_LI_HOST_RE = re.compile(
    r"https?://(?:mx|co|pe|ar|br|fr|es|uk|in|pl|de|pt|ro|au|sg|hk|nl|it|ie)\.linkedin\.com/",
    re.IGNORECASE,
)
_MULTI_COUNTRY_REGION_RE = re.compile(
    r"\b(?:latam|latin\s+america|south\s+america|central\s+america|americas|north\s+america|"
    r"worldwide|everywhere|anywhere\s+globally|anywhere\s+in\s+the\s+world|work\s+from\s+any\s+country|"
    r"global(?:ly)?\s+remote|remote\s+global|any\s+location|no\s+location\s+restrictions?|"
    r"open\s+internationally|western\s+hemisphere|anywhere(?!\s+in\s+(?:the\s+)?[A-Za-zÀ-ÿ]))\b",
    re.IGNORECASE,
)
_LATAM_MULTI_REGION_RE = re.compile(
    r"\b(?:americas|latam|latin\s+america|south\s+america|central\s+america|western\s+hemisphere|nearshore)\b",
    re.IGNORECASE,
)
_CHILE_LOC_RE = re.compile(r"\b(?:chile|santiago|valpara[íi]so)\b", re.IGNORECASE)


def eligible_remote(posting: Posting) -> RemoteEligibility:
    """Check whether a remote posting is open to a candidate working from Canada or LATAM/worldwide.

    Rules:
    - Uses Wellfound's 'Hires remotely in' / 'Remote only in' field as the real allowed region when present.
    - Parses LinkedIn/GetOnBoard workplace type (remote/hybrid/onsite) and drops hybrid/onsite outside Canada.
    - Drops postings limited to a US state/city, or a single non-Canadian country (unless that country is Chile
      and the job is 100% remote).
    - Drops closed postings ('no longer accepting applications').
    """
    from job_assistant.cv.jd import extract_wellfound_allowed_region, is_closed_posting, parse_workplace_type

    loc = (posting.location or "").strip()
    text = (posting.text or "").strip()
    comp = (posting.company or "").strip()
    url = (posting.url or "").strip()

    wf_region = extract_wellfound_allowed_region(text) or extract_wellfound_allowed_region(loc)
    effective_loc = wf_region if wf_region else loc
    blob = f"{posting.title}\n{effective_loc}\n{loc}\n{text}"

    # Determine employment type first
    if _EOR_RE.search(blob):
        emp_type = "EOR"
    elif _CONTRACTOR_RE.search(blob):
        emp_type = "contractor"
    else:
        emp_type = "employee"

    # Closed postings
    if is_closed_posting(blob):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    # Hard disqualifiers
    if _DISQUALIFY_CLEARANCE_RE.search(blob):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")
    if _DISQUALIFY_US_RE.search(blob):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")
    if _DISQUALIFY_EU_UK_RE.search(blob):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")
    if _DISQUALIFY_PORTUGUESE_BRAZIL_RE.search(blob) or "br.linkedin.com" in url or "fr.linkedin.com" in url:
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")
    if _DISQUALIFY_SINGLE_COUNTRY_RE.search(blob):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    has_canada = bool(_ELIGIBLE_CANADA_RE.search(effective_loc) or _ELIGIBLE_CANADA_RE.search(text))
    has_worldwide = bool(_ELIGIBLE_WORLDWIDE_RE.search(effective_loc) or _ELIGIBLE_WORLDWIDE_RE.search(text))
    has_multi_region = bool(_MULTI_COUNTRY_REGION_RE.search(effective_loc) or _MULTI_COUNTRY_REGION_RE.search(text))

    # Workplace type check: drop hybrid or onsite postings outside Canada
    wp_type = parse_workplace_type(text, effective_loc)
    if wp_type in ("hybrid", "onsite") and not has_canada:
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    # Drop postings limited to a US state or US city (in allowed_region / location / inline 'Location: ...')
    inline_loc_m = re.search(r"\bLocation\s*:\s*([^\n]{3,80})", text)
    inline_loc = inline_loc_m.group(1) if inline_loc_m else ""
    if (_US_STATE_OR_CITY_ONLY_RE.search(effective_loc) or _US_STATE_OR_CITY_ONLY_RE.search(inline_loc)) and not (has_canada or has_worldwide):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    # Exception: Chile 100% remote is eligible
    is_chile_loc = bool(_CHILE_LOC_RE.search(effective_loc) or "cl.linkedin.com" in url)
    if is_chile_loc and not has_multi_region and not has_canada:
        if wp_type in ("hybrid", "onsite"):
            return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")
        return RemoteEligibility(True, "Chile (100% Remote)", emp_type, "ok", market="Chile remote")

    # Drop postings limited to a single non-Canadian country (unless multi-country LATAM/Americas/Worldwide/Canada is stated)
    if (_SINGLE_NON_CA_COUNTRY_LOC_RE.search(effective_loc) or _SINGLE_COUNTRY_LI_HOST_RE.search(url)) and not (
        has_multi_region or has_canada or has_worldwide
    ):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    # Reject explicit non-Canadian timezone requirements (>4h outside UTC-3..UTC-8) unless worldwide/Canada/Americas
    has_non_ca_tz = bool(_NON_CA_TZ_RE.search(blob))
    has_americas = bool(
        _LATAM_MULTI_REGION_RE.search(effective_loc)
        or _LATAM_MULTI_REGION_RE.search(text)
        or _LATAM_NEARSHORE_COMPANIES_RE.search(comp)
    )
    has_eor = bool(_EOR_RE.search(blob))
    has_spain = bool(_ELIGIBLE_SPAIN_RE.search(effective_loc) or _ELIGIBLE_SPAIN_RE.search(text))
    has_us = bool(_US_MENTION_RE.search(effective_loc) or _US_MENTION_RE.search(text))

    if has_non_ca_tz and _TZ_OVERLAP_CONTEXT_RE.search(blob) and not (has_canada or has_americas or has_worldwide):
        return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")

    if has_canada:
        market = "USA remote" if (has_us or has_eor) else "Canada"
        return RemoteEligibility(True, wf_region or "Canada / North America", emp_type, "ok", market=market)
    if has_us:
        return RemoteEligibility(True, wf_region or "USA / North America Remote", emp_type, "ok", market="USA remote")
    if has_americas:
        return RemoteEligibility(True, wf_region or "Americas / LATAM", emp_type, "ok", market="LATAM")
    if has_worldwide:
        return RemoteEligibility(True, wf_region or "Worldwide / Anywhere", emp_type, "ok", market="Global")
    if has_eor:
        market = "USA remote" if has_us else "Global"
        return RemoteEligibility(True, wf_region or "EOR (Deel/Remote/Oyster)", "EOR", "ok", market=market)
    if has_spain:
        return RemoteEligibility(
            True, wf_region or "Spain (Remote, no EU residency)", emp_type, "ok", market="Global", low_priority=True
        )

    return RemoteEligibility(False, "", emp_type, "outside_remote_eligibility")


def soft_penalty_score(base_fit: int, text: str) -> tuple[int, list[str]]:
    """Lower score (never drop) when secondary hard skills (Angular, React, K8s, Splunk, Dynatrace, Guidewire) appear."""
    hits = [name for name, pat in SOFT_PENALTY_SKILLS if pat.search(text or "")]
    penalty = min(SOFT_PENALTY_MAX, len(hits) * SOFT_PENALTY_PER_SKILL)
    return max(0, base_fit - penalty), hits


# --- Isolated source fetchers (each logs errors and never raises) ---

def _safe_rss_items(xml_text: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    root = ET.fromstring(xml_text)
    for item in root.findall(".//item"):
        items.append({
            "title": (item.findtext("title") or "").strip(),
            "link": (item.findtext("link") or "").strip(),
            "description": html_to_text(item.findtext("description") or ""),
            "pubDate": (item.findtext("pubDate") or "").strip(),
            "region": (item.findtext("region") or "").strip(),
        })
    return items


def _parse_rss_date(raw: str) -> str:
    if not raw:
        return ""
    for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.strip()[:31], fmt).date().isoformat()
        except Exception:
            continue
    return raw[:10] if re.match(r"\d{4}-\d{2}-\d{2}", raw) else ""


def fetch_remotive(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://remotive.com/api/remote-jobs?search=java")
        r.raise_for_status()
        out = []
        for j in r.json().get("jobs", []):
            sal = j.get("salary") or ""
            desc = html_to_text(j.get("description", ""))
            if sal:
                desc = f"Salary: {sal}\n\n{desc}"
            out.append(Posting(
                source="remotive",
                company=str(j.get("company_name") or ""),
                title=str(j.get("title") or ""),
                location=str(j.get("candidate_required_location") or "Worldwide"),
                url=str(j.get("url") or ""),
                text=desc,
                posted_at=str(j.get("publication_date") or "")[:10],
            ))
        return out, []
    except Exception as e:
        return [], [f"Remotive: {e}"]


def fetch_remoteok(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://remoteok.com/api")
        r.raise_for_status()
        raw = r.json()
        out = []
        for j in raw[1:] if isinstance(raw, list) else []:
            if not isinstance(j, dict):
                continue
            tags = " ".join(j.get("tags") or [])
            title = str(j.get("position") or "")
            desc = html_to_text(j.get("description") or "")
            if not re.search(r"\b(java|spring|backend|support)\b", f"{title} {tags}", re.IGNORECASE):
                continue
            sal_min, sal_max = j.get("salary_min"), j.get("salary_max")
            if sal_min and sal_max:
                desc = f"Salary: ${int(sal_min):,}–${int(sal_max):,} USD\n\n{desc}"
            out.append(Posting(
                source="remoteok",
                company=str(j.get("company") or ""),
                title=title,
                location=str(j.get("location") or "Worldwide"),
                url=str(j.get("url") or j.get("apply_url") or ""),
                text=desc,
                posted_at=str(j.get("date") or "")[:10],
            ))
        return out, []
    except Exception as e:
        return [], [f"RemoteOK: {e}"]


def fetch_wwr(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    feeds = (
        "https://weworkremotely.com/categories/remote-programming-jobs.rss",
        "https://weworkremotely.com/categories/remote-devops-sysadmin-jobs.rss",
    )
    out: list[Posting] = []
    errors: list[str] = []
    for feed_url in feeds:
        try:
            r = client.get(feed_url)
            r.raise_for_status()
            for it in _safe_rss_items(r.text):
                raw_title = it["title"]
                if ":" in raw_title:
                    comp, title = [x.strip() for x in raw_title.split(":", 1)]
                else:
                    comp, title = "", raw_title
                out.append(Posting(
                    source="weworkremotely",
                    company=comp,
                    title=title,
                    location=it["region"] or "Worldwide",
                    url=it["link"],
                    text=it["description"],
                    posted_at=_parse_rss_date(it["pubDate"]),
                ))
        except Exception as e:
            errors.append(f"WeWorkRemotely ({feed_url.rsplit('/', 1)[-1]}): {e}")
    return out, errors


def fetch_himalayas(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://himalayas.app/jobs/api?limit=50&q=java")
        r.raise_for_status()
        out = []
        for j in r.json().get("jobs", []):
            locs = j.get("locationRestrictions") or ["Worldwide"]
            loc = ", ".join(locs) if isinstance(locs, list) else str(locs)
            desc = html_to_text(j.get("description") or j.get("excerpt") or "")
            lo, hi = j.get("minSalary"), j.get("maxSalary")
            cur = j.get("currency") or "USD"
            if lo and hi:
                desc = f"Salary: ${int(lo):,}–${int(hi):,} {cur}\n\n{desc}"
            pub = ""
            if j.get("pubDate"):
                try:
                    pub = datetime.fromtimestamp(int(j["pubDate"]), tz=timezone.utc).date().isoformat()
                except Exception:
                    pass
            out.append(Posting(
                source="himalayas",
                company=str(j.get("companyName") or ""),
                title=str(j.get("title") or ""),
                location=loc or "Worldwide",
                url=str(j.get("applicationLink") or j.get("guid") or ""),
                text=desc,
                posted_at=pub,
            ))
        return out, []
    except Exception as e:
        return [], [f"Himalayas: {e}"]


def fetch_working_nomads(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://www.workingnomads.com/api/exposed_jobs/")
        r.raise_for_status()
        out = []
        for j in r.json() if isinstance(r.json(), list) else []:
            title = str(j.get("title") or "")
            tags = str(j.get("tags") or "")
            if not re.search(r"\b(java|spring|backend)\b", f"{title} {tags}", re.IGNORECASE):
                continue
            out.append(Posting(
                source="workingnomads",
                company=str(j.get("company_name") or ""),
                title=title,
                location=str(j.get("location") or "Worldwide"),
                url=str(j.get("url") or ""),
                text=html_to_text(j.get("description") or ""),
                posted_at=str(j.get("pub_date") or "")[:10],
            ))
        return out, []
    except Exception as e:
        return [], [f"WorkingNomads: {e}"]


def fetch_jobspresso(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://jobspresso.co/feed/?post_type=job_listing")
        r.raise_for_status()
        out = []
        for it in _safe_rss_items(r.text):
            out.append(Posting(
                source="jobspresso",
                company="",
                title=it["title"],
                location=it["region"] or "Worldwide",
                url=it["link"],
                text=it["description"],
                posted_at=_parse_rss_date(it["pubDate"]),
            ))
        return out, []
    except Exception as e:
        return [], [f"Jobspresso: {e}"]


def fetch_remoteco(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://remote.co/remote-jobs/developer/feed/")
        r.raise_for_status()
        out = []
        for it in _safe_rss_items(r.text):
            out.append(Posting(
                source="remote.co",
                company="",
                title=it["title"],
                location="Remote",
                url=it["link"],
                text=it["description"],
                posted_at=_parse_rss_date(it["pubDate"]),
            ))
        return out, []
    except Exception as e:
        return [], [f"Remote.co: {e}"]


def fetch_justremote(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get("https://justremote.co/remote-developer-jobs")
        r.raise_for_status()
        # Public HTML fallback: extract job links if SSR JSON/anchors exist
        out: list[Posting] = []
        for m in re.finditer(r'href="(/remote-developer-jobs/[^"]+)"[^>]*>([^<]{5,120})<', r.text):
            slug, title = m.group(1), html_to_text(m.group(2))
            if re.search(r"\b(java|spring|backend)\b", title, re.IGNORECASE):
                out.append(Posting(
                    source="justremote",
                    company="",
                    title=title,
                    location="Worldwide",
                    url=f"https://justremote.co{slug}",
                    text=title,
                ))
        return out, []
    except Exception as e:
        return [], [f"JustRemote: {e}"]


def fetch_getonboard_global(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """GetOnBoard public API: remote jobs across any country."""
    out: list[Posting] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    for q in ("java", "spring boot", "backend java"):
        try:
            r = client.get(
                "https://www.getonbrd.com/api/v0/search/jobs",
                params={"query": q, "per_page": 30, "page": 1, "expand": '["company"]'},
            )
            r.raise_for_status()
            for item in r.json().get("data") or []:
                jid = str(item.get("id") or "")
                if jid in seen_ids:
                    continue
                seen_ids.add(jid)
                attrs = item.get("attributes") or {}
                if not attrs.get("remote", False):
                    continue
                comp = ((attrs.get("company") or {}).get("data") or {}).get("attributes", {}).get("name", "")
                countries = ", ".join(str(c) for c in (attrs.get("countries") or [])) or "LATAM / Remote"
                pub = ""
                if attrs.get("published_at"):
                    pub = datetime.fromtimestamp(int(attrs["published_at"]), tz=timezone.utc).date().isoformat()
                desc = chile._text(attrs)
                if attrs.get("min_salary") or attrs.get("max_salary"):
                    lo = attrs.get("min_salary") or "?"
                    hi = attrs.get("max_salary") or "?"
                    desc = f"Salary: ${lo}–${hi} USD/month\n\n{desc}"
                out.append(Posting(
                    source="getonboard-global",
                    company=comp,
                    title=str(attrs.get("title") or ""),
                    location=f"Remote ({countries})",
                    url=(item.get("links") or {}).get("public_url", ""),
                    text=desc,
                    posted_at=pub,
                ))
        except Exception as e:
            errors.append(f"GetOnBoard Global ({q}): {e}")
    return out, errors


def fetch_torre(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.post(
            "https://search.torre.co/opportunities/_search?size=20&offset=0",
            json={"and": [{"skill/role": {"text": "Java", "proficiency": "proficient"}}, {"remote": {"term": True}}]},
        )
        r.raise_for_status()
        out = []
        for j in r.json().get("results") or []:
            orgs = j.get("organizations") or []
            comp = str(orgs[0].get("name") or "") if orgs else ""
            locs = ", ".join(str(x) for x in (j.get("locations") or [])) or "Remote / LATAM"
            comp_obj = j.get("compensation") or {}
            sal_data = comp_obj.get("data") or {}
            sal_line = ""
            if sal_data.get("minAmount") and sal_data.get("maxAmount"):
                cur = sal_data.get("currency") or "USD"
                per = sal_data.get("periodicity") or "yearly"
                sal_line = f"Salary: ${int(sal_data['minAmount']):,}–${int(sal_data['maxAmount']):,} {cur} ({per})\n\n"
            oid = str(j.get("id") or "")
            skills = ", ".join(str(s.get("name") or "") for s in (j.get("skills") or []))
            out.append(Posting(
                source="torre.ai",
                company=comp,
                title=str(j.get("objective") or ""),
                location=locs,
                url=f"https://torre.ai/post/{oid}" if oid else "",
                text=f"{sal_line}Skills: {skills}",
                posted_at=str(j.get("created") or "")[:10],
            ))
        return out, []
    except Exception as e:
        return [], [f"Torre.ai: {e}"]


def fetch_latam_platforms(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Fetch public remote Java listings from LATAM/global platforms (Lemon.io, Arc.dev, BairesDev, etc.) via Jobicy/public APIs."""
    out: list[Posting] = []
    errors: list[str] = []
    try:
        r = client.get("https://jobicy.com/api/v2/remote-jobs?count=25&tag=java")
        r.raise_for_status()
        for j in r.json().get("jobs") or []:
            lo, hi = j.get("annualSalaryMin"), j.get("annualSalaryMax")
            cur = j.get("salaryCurrency") or "USD"
            desc = html_to_text(j.get("jobDescription") or j.get("jobExcerpt") or "")
            if lo and hi:
                desc = f"Salary: ${int(lo):,}–${int(hi):,} {cur}\n\n{desc}"
            out.append(Posting(
                source="jobicy",
                company=str(j.get("companyName") or ""),
                title=str(j.get("jobTitle") or ""),
                location=str(j.get("jobGeo") or "Anywhere"),
                url=str(j.get("url") or ""),
                text=desc,
                posted_at=str(j.get("pubDate") or "")[:10],
            ))
    except Exception as e:
        errors.append(f"Jobicy/LATAM feed: {e}")
    return out, errors


def fetch_turing(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Fetch public remote developer listings from Turing (Americas/Worldwide; non-fatal)."""
    try:
        r = client.get("https://www.turing.com/jobs/remote-java-developer-jobs")
        r.raise_for_status()
        out: list[Posting] = []
        seen: set[str] = set()
        for m in re.finditer(r'href="(/jobs/[^"]+)"[^>]*>([^<]{5,120})<', r.text, re.IGNORECASE):
            slug, title = m.group(1), html_to_text(m.group(2))
            url = f"https://www.turing.com{slug}"
            if url in seen or not re.search(r"\b(java|spring|backend|analyst|qa|support|data)\b", title, re.IGNORECASE):
                continue
            seen.add(url)
            out.append(Posting(
                source="turing",
                company="Turing",
                title=title,
                location="Worldwide / Americas",
                url=url,
                text=f"{title}\nRemote Americas / Worldwide contractor role via Turing.",
            ))
        return out, []
    except Exception as e:
        return [], [f"Turing: {e}"]


def fetch_arc_dev(client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Fetch public remote developer listings from Arc.dev (Americas/Worldwide; non-fatal)."""
    try:
        r = client.get("https://arc.dev/remote-jobs/java")
        r.raise_for_status()
        out: list[Posting] = []
        seen: set[str] = set()
        for m in re.finditer(r'href="(/remote-jobs/details/[^"]+)"[^>]*>([^<]{5,120})<', r.text, re.IGNORECASE):
            slug, title = m.group(1), html_to_text(m.group(2))
            url = f"https://arc.dev{slug}"
            if url in seen or not re.search(r"\b(java|spring|backend|analyst|qa|support|data)\b", title, re.IGNORECASE):
                continue
            seen.add(url)
            out.append(Posting(
                source="arc.dev",
                company="Arc.dev",
                title=title,
                location="Worldwide / Americas",
                url=url,
                text=f"{title}\nRemote Americas / Worldwide role via Arc.dev.",
            ))
        return out, []
    except Exception as e:
        return [], [f"Arc.dev: {e}"]


USA_REMOTE_ROLE_QUERIES: tuple[str, ...] = (
    "Java Backend Developer",
    "Spring Boot Developer",
    "Oracle PL/SQL Developer",
    "Business Systems Analyst",
    "Application Support Engineer",
    "Data Analyst",
)


def _parse_linkedin_guest_cards(html: str, default_loc: str, source: str) -> list[Posting]:
    """Parse LinkedIn guest job search HTML cards into Postings."""
    out: list[Posting] = []
    seen: set[str] = set()
    card_re = re.compile(
        r'<a[^>]+class="[^"]*base-card__full-link[^"]*"[^>]+href="([^"?]+)(?:\?[^"]*)?"[^>]*>.*?'
        r'<h3[^>]+class="[^"]*base-search-card__title[^"]*"[^>]*>(.*?)</h3>.*?'
        r'<h4[^>]+class="[^"]*base-search-card__subtitle[^"]*"[^>]*>(.*?)</h4>.*?'
        r'<span[^>]+class="[^"]*job-search-card__location[^"]*"[^>]*>(.*?)</span>',
        re.IGNORECASE | re.DOTALL,
    )
    for m in card_re.finditer(html):
        url = m.group(1).strip()
        if url in seen:
            continue
        seen.add(url)
        title = html_to_text(m.group(2)).strip()
        company = html_to_text(m.group(3)).strip()
        loc = html_to_text(m.group(4)).strip() or default_loc
        out.append(Posting(
            source=source,
            company=company,
            title=title,
            location=f"{loc} (Remote)",
            url=url,
            text=f"{title} at {company} ({loc}, Remote).",
        ))
    return out


def fetch_linkedin_usa_canada_remote(
    client: httpx.Client,
    queries: tuple[str, ...] = USA_REMOTE_ROLE_QUERIES,
) -> tuple[list[Posting], list[str]]:
    """Fetch LinkedIn public guest listings for (United States + Remote) and (Canada + Remote)."""
    out: list[Posting] = []
    errors: list[str] = []
    seen_urls: set[str] = set()
    for loc in ("United States", "Canada"):
        for kw in queries:
            try:
                url = (
                    "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
                    f"?keywords={quote_plus(kw)}&location={quote_plus(loc)}&f_WT=2&f_TPR=r1209600&start=0"
                )
                r = client.get(url)
                if r.status_code == 200:
                    for p in _parse_linkedin_guest_cards(r.text, loc, f"linkedin-remote-{loc.lower().replace(' ', '-')}"):
                        if p.url not in seen_urls:
                            seen_urls.add(p.url)
                            out.append(p)
                else:
                    errors.append(f"LinkedIn Remote ({loc} / {kw}): HTTP {r.status_code}")
            except Exception as e:
                errors.append(f"LinkedIn Remote ({loc} / {kw}): {e}")
    return out, errors


def _extract_wellfound_jobs(html: str) -> list[tuple[str, str, str]]:
    """Extract (company_name, job_title, job_url) from a Wellfound role page in document order."""
    token_re = re.compile(
        r'href="/company/([^"/?"#]+)"[^>]*>(.*?)</a|'
        r'<h2[^>]*>([^<]{2,80})</h2>|'
        r'href="(/jobs/\d+-[^"]+)"[^>]*>([^<]{5,120})<',
        re.IGNORECASE | re.DOTALL,
    )
    current_company = ""
    seen_urls: set[str] = set()
    results: list[tuple[str, str, str]] = []
    for m in token_re.finditer(html):
        comp_slug, comp_inner, h2_text, job_href, job_title = m.groups()
        if comp_slug:
            cleaned = html_to_text(comp_inner or "").strip()
            # Ignore generic link labels like "View company" or "Learn more"
            if cleaned and len(cleaned) <= 60 and not re.search(r"\b(view|learn|more|jobs|openings)\b", cleaned, re.I):
                current_company = cleaned
            else:
                current_company = comp_slug.replace("-", " ").title()
        elif h2_text:
            cleaned_h2 = html_to_text(h2_text).strip()
            if cleaned_h2 and len(cleaned_h2) <= 60 and not re.search(r"\b(remote|jobs|developer|engineer|analyst)\b", cleaned_h2, re.I):
                current_company = cleaned_h2
        elif job_href and job_title:
            url = f"https://wellfound.com{job_href}"
            title = html_to_text(job_title).strip()
            if url not in seen_urls and title:
                seen_urls.add(url)
                results.append((current_company or "Startup (via Wellfound)", title, url))
    return results


def fetch_wellfound_remote(
    client: httpx.Client,
    queries: tuple[str, ...] = USA_REMOTE_ROLE_QUERIES,
) -> tuple[list[Posting], list[str]]:
    """Fetch remote roles from Wellfound with the real hiring company extracted (non-fatal)."""
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    for slug in ("java-developer", "backend-developer", "data-analyst", "business-analyst"):
        try:
            r = client.get(f"https://wellfound.com/role/r/{slug}")
            if r.status_code == 200:
                for comp, title, url in _extract_wellfound_jobs(r.text):
                    if url not in seen:
                        seen.add(url)
                        out.append(Posting(
                            source="wellfound",
                            company=comp,
                            title=title,
                            location="United States / North America (Remote)",
                            url=url,
                            text=f"{title} at {comp}\nRemote role on Wellfound.",
                        ))
            else:
                errors.append(f"Wellfound ({slug}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Wellfound ({slug}): {e}")
    return out, errors


def fetch_dice_remote(
    client: httpx.Client,
    queries: tuple[str, ...] = USA_REMOTE_ROLE_QUERIES,
) -> tuple[list[Posting], list[str]]:
    """Fetch remote USA/North America roles from Dice (non-fatal)."""
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    for kw in queries:
        try:
            r = client.get(
                f"https://www.dice.com/jobs?q={quote_plus(kw)}&filters.workplaceTypes=Remote"
            )
            if r.status_code == 200:
                for m in re.finditer(
                    r'href="(https://www\.dice\.com/job-detail/[^"]+)"[^>]*>([^<]{4,140})<',
                    r.text,
                    re.I,
                ):
                    url = m.group(1).strip()
                    title = html_to_text(m.group(2)).strip()
                    if url not in seen and title:
                        seen.add(url)
                        out.append(Posting(
                            source="dice-remote",
                            company="",
                            title=title,
                            location="United States (Remote)",
                            url=url,
                            text=f"{title}\nRemote US / North America role listed on Dice.",
                        ))
            else:
                errors.append(f"Dice Remote ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"Dice Remote ({kw}): {e}")
    return out, errors


def fetch_builtin_remote(
    client: httpx.Client,
    queries: tuple[str, ...] = USA_REMOTE_ROLE_QUERIES,
) -> tuple[list[Posting], list[str]]:
    """Fetch remote roles from Built In (builtin.com/jobs/remote; non-fatal)."""
    out: list[Posting] = []
    errors: list[str] = []
    seen: set[str] = set()
    for kw in queries:
        try:
            r = client.get(f"https://builtin.com/jobs/remote?search={quote_plus(kw)}")
            if r.status_code == 200:
                for m in re.finditer(r'href="(/job/[^"]+)"[^>]*>([^<]{5,140})<', r.text, re.I):
                    url = f"https://builtin.com{m.group(1).strip()}"
                    title = html_to_text(m.group(2)).strip()
                    if url not in seen and title:
                        seen.add(url)
                        out.append(Posting(
                            source="builtin-remote",
                            company="",
                            title=title,
                            location="United States (Remote)",
                            url=url,
                            text=f"{title}\nRemote role listed on Built In.",
                        ))
            else:
                errors.append(f"BuiltIn Remote ({kw}): HTTP {r.status_code}")
        except Exception as e:
            errors.append(f"BuiltIn Remote ({kw}): {e}")
    return out, errors


def fetch_workable_board(company: str, token: str, client: httpx.Client) -> tuple[list[Posting], list[str]]:
    try:
        r = client.get(f"https://apply.workable.com/api/v1/widget/accounts/{token}")
        r.raise_for_status()
        out = []
        for j in r.json().get("jobs") or []:
            loc = ", ".join(filter(None, [j.get("city"), j.get("state"), j.get("country")]))
            if j.get("telecommuting"):
                loc = f"Remote ({loc})" if loc else "Remote"
            out.append(Posting(
                source=f"workable/{token}",
                company=company,
                title=str(j.get("title") or ""),
                location=loc or "Remote",
                url=str(j.get("url") or j.get("shortlink") or ""),
                text=html_to_text(j.get("description") or j.get("title") or ""),
                posted_at=str(j.get("published_on") or "")[:10],
            ))
        return out, []
    except Exception as e:
        return [], [f"{company} (workable/{token}): {e}"]


def fetch_remote_boards(boards: list[Board], client: httpx.Client) -> tuple[list[Posting], list[str]]:
    """Fetch Greenhouse/Lever/Ashby/Workable boards without letting any single board fail the run."""
    standard = [b for b in boards if b.ats in ("greenhouse", "lever", "ashby")]
    workable = [b for b in boards if b.ats == "workable"]
    out: list[Posting] = []
    errors: list[str] = []
    if standard:
        b_postings, b_errs = fetch_boards(standard)
        out.extend(b_postings)
        errors.extend(b_errs)
    for b in workable:
        wp, we = fetch_workable_board(b.company, b.token, client)
        out.extend(wp)
        errors.extend(we)
    return out, errors


@dataclass
class RemoteSearchResult:
    postings_found: int = 0
    added: int = 0
    duplicates_skipped: int = 0
    filtered_out: int = 0
    filtered_reasons: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def record_filtered(self, reason: str) -> None:
        self.filtered_out += 1
        self.filtered_reasons[reason] = self.filtered_reasons.get(reason, 0) + 1


def run_remote_global_search(
    path: Path,
    profile: CandidateProfile,
    roles: list[Role],
    remote_config: RemoteGlobalConfig,
    *,
    existing_urls: set[str],
    existing_keys: set[tuple[str, str]],
    company_counts_30d: Counter[str],
    rejected_90d: set[str],
    today: date | None = None,
    top_remote: int | None = None,
    min_fit: int = 50,
    title_exclude: list[str] | None = None,
) -> RemoteSearchResult:
    """Run the Remote Global track and append up to `top_remote` ranked postings to 'Postular Remoto'."""
    from job_assistant.discovery.unified_search import (
        ANALYST_ROLE_RE,
        COMPANY_CAP_30D,
        EXCLUDED_CORE_STACK_REGEX,
        MAX_ANALYST_PER_DAY,
        is_excluded_company,
        is_excluded_title,
        is_us_big_tech_staff,
        priority_boost,
    )

    today = today or date.today()
    cap = top_remote if top_remote is not None else remote_config.daily_cap
    res = RemoteSearchResult()

    postular.ensure_remote_sheet(path)

    # Also include existing URLs/keys from Postular Remoto itself
    try:
        for r in postular.table(path, postular.REMOTE_SHEET).rows():
            if r.get("link"):
                existing_urls.add(str(r["link"]).strip().rstrip("/"))
            if r.get("company") and r.get("role"):
                existing_keys.add((str(r["company"]).strip().lower(), str(r["role"]).strip().lower()))
    except Exception:
        pass

    postings: list[Posting] = []
    with httpx.Client(timeout=10, headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml, text/html"}) as client:
        fx_rates = fetch_fx_rates_to_cad(remote_config.fx_fallback, client=client)

        for fetcher in (
            fetch_remotive,
            fetch_remoteok,
            fetch_wwr,
            fetch_himalayas,
            fetch_working_nomads,
            fetch_jobspresso,
            fetch_remoteco,
            fetch_justremote,
            fetch_getonboard_global,
            fetch_torre,
            fetch_latam_platforms,
            fetch_turing,
            fetch_arc_dev,
            fetch_linkedin_usa_canada_remote,
            fetch_wellfound_remote,
            fetch_dice_remote,
            fetch_builtin_remote,
        ):
            fp, fe = fetcher(client)
            postings.extend(fp)
            res.errors.extend(fe)

        if remote_config.remote_boards:
            bp, be = fetch_remote_boards(remote_config.remote_boards, client)
            postings.extend(bp)
            res.errors.extend(be)

    res.postings_found = len(postings)
    scored: list[tuple[int, int, bool, str, dict[str, Any]]] = []
    seen_urls: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    excludes = title_exclude or [r"\bjunior\b", r"\bjr\.?\b", r"\bintern", r"new grad", r"\bmobile\b", r"\bios\b", r"\bandroid\b", r"front[- ]?end", r"\bsales\b"]
    is_java_prof = "java" in " ".join(profile.skills).lower() or "java" in (profile.title or "").lower()

    for p in postings:
        url_c = (p.url or "").strip().rstrip("/")
        comp_l = (p.company or "").strip().lower()
        role_l = (p.title or "").strip().lower()
        norm_c = normalize_company(p.company or "")
        blob = f"{p.title}\n{p.text or ''}"

        if is_java_prof and is_excluded_company(p.company or ""):
            res.record_filtered("active_interview_company")
            continue
        if norm_c and norm_c in rejected_90d:
            res.record_filtered("rejected_last_90d")
            continue
        if is_us_big_tech_staff(p.company or "", p.title or ""):
            res.record_filtered("us_big_tech_staff")
            continue
        if is_java_prof and EXCLUDED_CORE_STACK_REGEX.search(p.title) and not re.search(r"\bjava\b", p.title, re.IGNORECASE):
            res.record_filtered("excluded_core_stack")
            continue
        if is_excluded_title(p.title, excludes):
            res.record_filtered("excluded_title")
            continue

        # 14-day age limit
        posted_dt = as_date(p.posted_at) if p.posted_at else None
        if posted_dt and (today - posted_dt).days > remote_config.max_age_days:
            res.record_filtered("older_than_14d")
            continue

        # Dedupe
        if (url_c and (url_c in existing_urls or url_c in seen_urls)) or (
            comp_l and role_l and ((comp_l, role_l) in existing_keys or (comp_l, role_l) in seen_keys)
        ):
            res.duplicates_skipped += 1
            continue

        # Location eligibility check
        elig = eligible_remote(p)
        if not elig.eligible:
            res.record_filtered("outside_remote_eligibility")
            continue

        # Must mention Java / Spring / Oracle / SQL / BA / Support / Data (only for Java profile)
        if is_java_prof and not re.search(
            r"\b(java|spring\s*boot|spring|guidewire|oracle|pl/sql|sql|business\s+systems\s+analyst|"
            r"systems\s+analyst|application\s+support|production\s+support|data\s+analyst|bi\s+analyst)\b",
            blob,
            re.IGNORECASE,
        ):
            res.record_filtered("no_java_in_stack")
            continue

        if not chile.matches_a_role(p.title, roles):
            res.record_filtered("outside_role_families")
            continue

        matched = match_role(p.title, p.text, roles)
        if not matched:
            res.record_filtered("no_role_match")
            continue

        base_fit = score_role_fit(p.title, p.text, profile, company=p.company).score
        adj_fit, soft_hits = soft_penalty_score(base_fit, blob)
        if adj_fit < min_fit:
            res.record_filtered("below_min_fit")
            continue

        sal = parse_remote_salary(
            blob,
            rates=fx_rates,
            floor_cad=remote_config.floor_cad,
            employment_type=elig.employment_type,
            default_ask_usd=remote_config.default_ask_usd,
        )
        status = postular.STATUS_REVIEW if sal.needs_review else "Nuevo"
        notes = f"Fit {adj_fit}% | Suggested ask: {sal.suggested_ask}"
        if soft_hits:
            notes += f" | Soft-penalized gaps: {', '.join(soft_hits)}"
        if sal.below_floor:
            notes += " | Flags: below_85k_CAD"
        if sal.is_hourly_or_contractor:
            notes += f" | Flags: {elig.employment_type}"

        if url_c:
            seen_urls.add(url_c)
        if comp_l and role_l:
            seen_keys.add((comp_l, role_l))

        is_analyst = bool(ANALYST_ROLE_RE.search(p.title))
        boost = priority_boost(p.company or "", p.text or "") - (10 if elig.low_priority else 0)
        record = {
            "link": p.url or None,
            "company": p.company or None,
            "role": p.title or None,
            "location": p.location or "Remote",
            "country": "Remoto Global",
            "notes": notes,
            "description": p.text[:MAX_DESCRIPTION_CHARS] or None,
            "status": status,
            "fit": adj_fit,
            "source": p.source,
            "posted": posted_dt or today,
            "master_role": matched.role.name,
            "salary": sal.column_value,
            "region_allowed": elig.region_allowed,
            "employment_type": elig.employment_type,
            "currency": sal.currency,
            "market": elig.market,
        }
        scored.append((adj_fit + boost, adj_fit, is_analyst, norm_c, record))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    to_add: list[dict[str, Any]] = []
    analyst_added = 0
    for _rank, _fit, is_analyst, norm_c, record in scored:
        if norm_c and company_counts_30d[norm_c] >= COMPANY_CAP_30D:
            res.record_filtered("company_cap_30d")
            continue
        if is_analyst and analyst_added >= MAX_ANALYST_PER_DAY:
            res.record_filtered("analyst_daily_cap")
            continue
        to_add.append(record)
        if norm_c:
            company_counts_30d[norm_c] += 1
        if is_analyst:
            analyst_added += 1
        if len(to_add) >= cap:
            break

    if to_add:
        postular.table(path, postular.REMOTE_SHEET).append_many(to_add)
        res.added = len(to_add)

    return res

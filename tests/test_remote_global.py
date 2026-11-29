"""Tests for the Remote Global track: eligible_remote, FX conversion, soft penalties, and Postular Remoto sheet."""

from __future__ import annotations

from pathlib import Path
import openpyxl
import pytest

from job_assistant.cv import postular
from job_assistant.discovery.remote_global import (
    convert_to_cad,
    eligible_remote,
    linkedin_remote_search_urls,
    load_remote_config,
    parse_remote_salary,
    soft_penalty_score,
)
from job_assistant.discovery.sources import Posting
from job_assistant.tracker.template import create_tracker_template


def _posting(location: str, text: str = "", title: str = "Senior Java Developer", company: str = "Acme") -> Posting:
    return Posting(
        source="remotive",
        company=company,
        title=title,
        location=location,
        url="https://example.com/job/1",
        text=text,
        posted_at="2026-11-20",
    )


# --- 1. eligible_remote tests ---

@pytest.mark.parametrize("loc,text,expected_region", [
    ("Remote - Canada", "Full-time Java backend role in Canada.", "Canada"),
    ("North America", "Open to candidates in North America including Canada.", "Canada"),
    ("Worldwide", "Work from anywhere globally.", "Worldwide"),
    ("Remote", "Work from any country in the world.", "Worldwide"),
    ("LATAM", "100% remote across Latin America.", "LATAM"),
    ("Americas", "Remote across the Americas.", "Americas"),
    ("Remote", "Hired as a contractor via Deel (EOR).", "EOR"),
    ("Remote", "International hiring via Remote.com.", "EOR"),
    ("Remote", "Payroll handled via Oyster HR.", "EOR"),
])
def test_eligible_remote_accepts_valid_regions(loc: str, text: str, expected_region: str) -> None:
    res = eligible_remote(_posting(loc, text))
    assert res.eligible is True
    assert res.reason == "ok"
    assert expected_region.lower() in res.region_allowed.lower()


@pytest.mark.parametrize("loc,text", [
    ("Remote - US", "Java backend engineer. Must reside in the US."),
    ("United States", "Remote in the US. Requires US work authorization."),
    ("Remote", "US citizenship required for this position."),
    ("Remote", "Must hold a valid US Green Card or citizenship."),
    ("Remote - Europe", "EU work permit required."),
    ("Remote - UK", "Right to work in the UK only."),
    ("Remote - Canada", "Requires Secret clearance from federal government."),
    ("Remote - Europe", "Must work CET timezone hours (UTC+2) with 6h overlap."),
    ("Remote", "Working hours require IST timezone overlap."),
])
def test_eligible_remote_drops_ineligible(loc: str, text: str) -> None:
    res = eligible_remote(_posting(loc, text))
    assert res.eligible is False
    assert res.reason == "outside_remote_eligibility"


def test_eligible_remote_detects_employment_type() -> None:
    assert eligible_remote(_posting("Worldwide", "Hired via Deel EOR.")).employment_type == "EOR"
    assert eligible_remote(_posting("LATAM", "B2B independent contractor role.")).employment_type == "contractor"
    assert eligible_remote(_posting("Remote - Canada", "Permanent full-time employee.")).employment_type == "employee"


# --- 2. Currency conversion & Remote salary parsing ---

def test_currency_conversion_to_cad() -> None:
    fx = {"CAD": 1.0, "USD": 1.40, "EUR": 1.50, "GBP": 1.75}
    assert convert_to_cad(70_000, "USD", fx) == 98_000
    assert convert_to_cad(60_000, "EUR", fx) == 90_000
    assert convert_to_cad(50_000, "GBP", fx) == 87_500
    assert convert_to_cad(100_000, "CAD", fx) == 100_000


def test_parse_remote_salary_midpoint_floor_and_review_gate() -> None:
    fx = {"CAD": 1.0, "USD": 1.40, "EUR": 1.50, "GBP": 1.75}

    # USD range above 85k CAD equivalent -> employee qualifies, midpoint suggested
    s_ok = parse_remote_salary("Compensation: $80,000 - $100,000 USD", rates=fx, floor_cad=85_000, employment_type="employee")
    assert s_ok.currency == "USD"
    assert s_ok.cad_low == 112_000
    assert s_ok.cad_high == 140_000
    assert s_ok.suggested_ask == "$90,000 USD"
    assert s_ok.below_floor is False
    assert s_ok.needs_review is False

    # EUR range below 85k CAD equivalent (50k EUR = 75k CAD) -> Revisar
    s_low = parse_remote_salary("Salary: €45,000 - €50,000 EUR", rates=fx, floor_cad=85_000, employment_type="employee")
    assert s_low.currency == "EUR"
    assert s_low.cad_high == 75_000
    assert s_low.below_floor is True
    assert s_low.needs_review is True

    # Not posted -> suggest $70,000-$75,000 USD/yr
    s_none = parse_remote_salary("Senior Java Engineer worldwide remote", rates=fx, employment_type="employee")
    assert s_none.display == "Not posted"
    assert s_none.suggested_ask == "$70,000–$75,000 USD/yr"
    assert s_none.needs_review is False

    # Contractor / hourly -> always Revisar (never auto-ready)
    s_hr = parse_remote_salary("Rate: $65/hr USD", rates=fx, employment_type="contractor")
    assert s_hr.is_hourly_or_contractor is True
    assert s_hr.needs_review is True

    s_eor = parse_remote_salary("Salary: $90,000 - $110,000 USD", rates=fx, employment_type="EOR")
    assert s_eor.needs_review is True


# --- 3. Soft-penalty scoring ---

def test_soft_penalty_lowers_score_without_dropping() -> None:
    adj, hits = soft_penalty_score(80, "Requires Java, Spring Boot, Angular, Kubernetes, and Splunk.")
    assert adj < 80
    assert adj == 80 - 12
    assert set(hits) == {"Angular", "Kubernetes", "Splunk"}


# --- 4. Postular Remoto sheet creation & round-trip ---

def test_postular_remoto_sheet_creation_and_roundtrip(tmp_path: Path) -> None:
    xlsx = tmp_path / "tracker.xlsx"
    create_tracker_template(xlsx)
    created = postular.ensure_remote_sheet(xlsx)
    assert created is True

    wb = openpyxl.load_workbook(xlsx)
    assert postular.REMOTE_SHEET in wb.sheetnames
    ws = wb[postular.REMOTE_SHEET]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    assert "Country/Region allowed" in headers
    assert "Employment type (employee/contractor/EOR)" in headers
    assert "Currency" in headers
    assert "Salary" in headers
    assert "Estado" in headers

    # Append a Remote Global row and read it back via SheetTable
    tbl = postular.table(xlsx, postular.REMOTE_SHEET)
    tbl.append_many([{
        "link": "https://remotive.com/remote-jobs/123",
        "company": "GitLab",
        "role": "Senior Backend Engineer (Java)",
        "location": "Worldwide",
        "country": "Remoto Global",
        "status": "Revisar",
        "salary": "$90,000–$110,000 USD (~$124,200–$151,800 CAD) (ask: $100,000 USD)",
        "region_allowed": "Worldwide / Anywhere",
        "employment_type": "EOR",
        "currency": "USD",
    }])
    rows = tbl.rows()
    assert len(rows) == 1
    assert rows[0]["company"] == "GitLab"
    assert rows[0]["region_allowed"] == "Worldwide / Anywhere"
    assert rows[0]["employment_type"] == "EOR"
    assert rows[0]["currency"] == "USD"
    assert rows[0]["status"] == "Revisar"


# --- 5. Config & LinkedIn Remote URLs ---

def test_load_remote_config_and_linkedin_urls() -> None:
    cfg = load_remote_config(Path(r"C:\Users\felip\Agent-employment\data"))
    assert cfg.daily_cap == 5
    assert cfg.floor_cad == 85_000
    assert len(cfg.remote_boards) >= 19
    assert len(cfg.canada_staffing_boards) >= 10
    assert len(cfg.chile_boards) >= 4
    nearshore_names = {b.company for b in cfg.remote_boards}
    for expected in ("BairesDev", "Globant", "Encora", "Endava", "Softtek", "Applaudo", "Wizeline"):
        assert expected in nearshore_names
    urls = linkedin_remote_search_urls(cfg)
    assert len(urls) >= 21
    assert all("f_WT=2" in u for _, _, u in urls)


# --- 6. New Remote Markets (USA remote, LATAM nearshore, Mexico/Colombia/Argentina, Spain low-priority) ---

def test_new_remote_markets_classification_and_restrictions() -> None:
    # USA remote via Deel/Remote.com -> market = "USA remote"
    usa_eor = eligible_remote(_posting("United States (Remote)", "Hiring internationally via Deel EOR."))
    assert usa_eor.eligible is True
    assert usa_eor.market == "USA remote"

    # LATAM countries: Mexico, Colombia, Argentina -> market = "LATAM"
    for country in ("Mexico", "Colombia", "Argentina"):
        res = eligible_remote(_posting(f"Remote - {country} / LATAM", "100% remote across Latin America."))
        assert res.eligible is True
        assert res.market == "LATAM"

    # LATAM nearshore company (e.g. BairesDev / Wizeline / Softtek / Applaudo) -> market = "LATAM"
    near = eligible_remote(_posting("Remote", "Nearshore Java developer role.", company="BairesDev"))
    assert near.eligible is True
    assert near.market == "LATAM"

    # Spain remote without EU residency -> eligible, market = "Global", low_priority = True
    spain_ok = eligible_remote(_posting("Spain (Remote)", "100% remote contractor role open internationally."))
    assert spain_ok.eligible is True
    assert spain_ok.market == "Global"
    assert spain_ok.low_priority is True

    # Spain requiring EU residency -> dropped
    spain_eu = eligible_remote(_posting("Spain (Remote)", "EU residency required. Must reside in Spain."))
    assert spain_eu.eligible is False
    assert spain_eu.reason == "outside_remote_eligibility"

    # Single-country restriction the candidate can't work from -> dropped
    mex_only = eligible_remote(_posting("Mexico", "Mexico only. Must reside in Mexico."))
    assert mex_only.eligible is False
    assert mex_only.reason == "outside_remote_eligibility"


# --- 7. Canada Less-Senior Filter & 70% Min Fit ---

@pytest.mark.parametrize("title,excluded", [
    ("Java Developer", False),
    ("Senior Java Developer", False),
    ("Sr. Business Systems Analyst", False),
    ("Software Developer (Intermediate)", False),
    ("Software Developer II", False),
    ("Application Support Analyst", False),
    ("Production Support Analyst", False),
    ("Business Analyst", False),
    ("Business Systems Analyst", False),
    ("Data Analyst", False),
    ("BI Developer", False),
    ("QA Analyst", False),
    ("Implementation Specialist", False),
    ("Lead Software Developer", True),
    ("Principal Engineer", True),
    ("Staff Software Developer", True),
    ("Solutions Architect", True),
    ("Conseiller.ère en architecture d'intelligence d'affaires", True),
    ("Engineering Manager", True),
    ("Director of Engineering", True),
    ("Junior Java Developer", True),
    ("Software Developer Intern", True),
])
def test_canada_less_senior_title_filter(title: str, excluded: bool) -> None:
    from job_assistant.discovery.unified_search import CANADA_MIN_FIT, is_canada_senior_title

    assert is_canada_senior_title(title) is excluded
    assert CANADA_MIN_FIT == 60


# --- 8. Chile Remote Sources & Spanish Titles ---

def test_chile_remote_sources_and_spanish_titles() -> None:
    from job_assistant.cv.roles import load_roles
    from job_assistant.discovery.chile import CHILE_CAREER_PAGES, linkedin_chile_remote_urls, matches_a_role

    li_urls = linkedin_chile_remote_urls()
    assert len(li_urls) >= 6
    assert all("location=Chile" in u and "f_WT=2" in u for _, u in li_urls)

    career_names = {name for name, _ in CHILE_CAREER_PAGES}
    for company in ("Accenture Chile", "NTT Data Chile", "Globant", "Sonda", "Falabella Tech", "Banco de Chile", "BCI"):
        assert company in career_names

    roles = load_roles(Path(r"C:\Users\felip\Agent-employment\data"))
    for es_title in (
        "Desarrollador Java",
        "Analista de Sistemas",
        "Analista Funcional",
        "Analista QA",
        "Analista de Datos/BI",
        "Soporte de Aplicaciones",
    ):
        assert matches_a_role(es_title, roles) is True


# --- 9. Spanish Language Detection for LATAM Postings & Market Column ---

def test_spanish_language_detection_and_market_column(tmp_path: Path) -> None:
    from job_assistant.tailoring.market import is_spanish_text

    latam_es_jd = (
        "Buscamos Desarrollador Java o Analista de Sistemas para trabajo 100% remoto en empresa "
        "de tecnología. Requisitos: experiencia en sistemas, datos, soporte, calidad y pruebas. "
        "Beneficios y contrato remoto con nuestro equipo."
    )
    assert is_spanish_text(latam_es_jd) is True
    assert postular.choose_language("auto", latam_es_jd) == "es"
    assert postular.choose_language("", "We are looking for a Java developer to join our team with experience and skills.") == "en"

    xlsx = tmp_path / "tracker.xlsx"
    create_tracker_template(xlsx)
    postular.ensure_sheet(xlsx)
    postular.ensure_remote_sheet(xlsx)
    wb = openpyxl.load_workbook(xlsx)
    for sheet_name in (postular.SHEET, postular.REMOTE_SHEET):
        ws = wb[sheet_name]
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        assert "Market" in headers
    assert set(postular.MARKET_OPTIONS) == {"Canada", "Chile remote", "USA remote", "LATAM", "Global"}


# --- 10. Fit Scoring Accuracy (Penalties & Core Boosts) ---

def test_score_role_fit_penalties_and_boosts() -> None:
    from job_assistant.profile.candidate import CandidateProfile
    from job_assistant.scoring.fit import score_role_fit

    prof = CandidateProfile(
        name="Felipe",
        title="Senior Java Developer",
        years_experience=13,
        skills=["Java 17", "Spring Boot", "Microservices", "REST APIs", "Oracle PL/SQL", "SQL Server", "PostgreSQL", "AWS"],
    )

    # Edtech solutions consulting / pre-sales -> heavily penalized below 70%
    edtech = score_role_fit(
        "Solutions Consultant - Education",
        "Brightspace LMS edtech role in higher education institution. Support the sales process and sales presentations.",
        prof,
    )
    assert edtech.score < 30

    # French-only BI architecture -> heavily penalized below 70%
    fr_bi = score_role_fit(
        "Conseiller.ère en architecture d'intelligence d'affaires",
        "Un architecte en intelligence d'affaires responsable de l'architecture.",
        prof,
    )
    assert fr_bi.score < 50

    # QA automation as core (Selenium / Playwright) -> penalized
    qa_auto = score_role_fit(
        "Senior QA Automation Engineer",
        "Build test automation frameworks with Selenium, Playwright, Cypress, Java and SQL.",
        prof,
    )
    assert qa_auto.score < 70

    # Core Java 17 + Spring Boot + Oracle PL/SQL -> boosted >= 85%
    java_core = score_role_fit(
        "Senior Java Developer",
        "Java 17, Spring Boot microservices, REST APIs, Oracle PL/SQL and SQL query tuning for insurance systems.",
        prof,
    )
    assert java_core.score >= 85

    # Core Business Systems Analyst in Insurance -> boosted >= 75%
    bsa_ins = score_role_fit(
        "Business Systems Analyst",
        "Requirements gathering, policy administration and claims systems in P&C insurance with SQL Server and Oracle.",
        prof,
    )
    assert bsa_ins.score >= 75


# --- 11. Headline Normalization, Test Plans/Cases Block, Wellfound Company & '5 years with Spring Boot' ---

def test_headline_normalization_and_spring_boot_5_years() -> None:
    from job_assistant.agents.resume_writer import normalize_headline
    from job_assistant.cv.checks import unsupported_claim_terms, unsupported_numbers
    from job_assistant.cv.content import Bullet, JobBullets, ResumeContent
    from job_assistant.discovery.remote_global import _extract_wellfound_jobs

    assert normalize_headline("Ingeniero de Software Full-Stack", "es") == "Desarrollador Java Backend"
    assert normalize_headline("Senior Full Stack Java Developer", "en") == "Java Backend Developer"
    assert normalize_headline("Data Engineer", "en") == "Data / BI Analyst"
    assert normalize_headline("Ingeniero de Datos Especialista", "es") == "Analista de Datos / BI"
    assert normalize_headline("Senior QA Automation Developer", "en") == "QA / Test Analyst (Functional and Data Validation)"
    assert normalize_headline("QA Automatizador/a (LATAM)", "es") == "Analista QA (Validación Funcional y de Datos)"
    assert normalize_headline("Bilingual Product Support Analyst (Canadian French)", "en") == "Bilingual Product Support Analyst (Canadian French)"

    content = ResumeContent(
        title="Java Backend Developer",
        summary="Software developer with 13+ years in insurance and financial technology, including 5 years with Spring Boot.",
        competencies=["Java 8/17", "Spring Boot"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Built services", rest="across 24 sprints.")])],
        tools=["Java 8/17", "Spring Boot"],
        methodologies=["Agile"],
    )
    source = "13+ years experience. UST Global August 2021 – July 2026 (24 sprints). Java 8/17, Spring Boot."
    assert "5" not in unsupported_numbers(content, source)

    # Fact verifier blocks 'test plans' and 'test cases'
    qa_bad = ResumeContent(
        title="QA / Test Analyst (Functional and Data Validation)",
        summary="QA Analyst writing test plans and test cases from requirements.",
        competencies=["SQL", "UAT"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Validated data", rest="across 24 sprints.")])],
        tools=["SQL"],
        methodologies=["Agile"],
    )
    flagged = unsupported_claim_terms(qa_bad, source, "en")
    assert "test plan" in flagged or "test case" in flagged

    # Wellfound company extraction
    sample_wf = (
        '<a href="/company/fintech-labs">Fintech Labs</a>'
        '<a href="/jobs/4908830-java-developer">Senior Java Backend Developer</a>'
    )
    assert _extract_wellfound_jobs(sample_wf) == [
        ("Fintech Labs", "Senior Java Backend Developer", "https://wellfound.com/jobs/4908830-java-developer")
    ]


# --- 12. AWS Exam-Pending Verifier, Unverified Adjectives Block & Repeated Phrase Deduplication ---

def test_aws_qualifier_unverified_adjectives_and_repeated_phrases() -> None:
    from job_assistant.cv.checks import (
        in_progress_certification_claims,
        repeated_phrases,
        unsupported_claim_terms,
    )
    from job_assistant.cv.content import Bullet, JobBullets, ResumeContent, deduplicate_repeated_phrases

    source_with_aws_pending = (
        "13+ years experience. UST Global August 2021 – July 2026. "
        "Certifications: AWS Cloud Practitioner (course completed, exam pending) • "
        "PMP: in progress (application approved, exam pending)"
    )

    # 1. Bare 'AWS Cloud Practitioner' in summary without '(course completed, exam pending)' is blocked
    cv_bare_aws = ResumeContent(
        title="Senior Java Developer",
        summary="Senior Java Developer with 13+ years in insurance technology. AWS Cloud Practitioner.",
        competencies=["Java 8/17"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Built services", rest="in Java.")])],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert "AWS Cloud Practitioner" in in_progress_certification_claims(cv_bare_aws, source_with_aws_pending)

    # 2. 'certified' next to AWS is blocked even if exam pending is elsewhere
    cv_cert_aws = ResumeContent(
        title="Senior Java Developer",
        summary="Senior Java Developer and certified AWS practitioner.",
        competencies=["Java 8/17"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Built services", rest="in Java.")])],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert any("AWS" in c for c in in_progress_certification_claims(cv_cert_aws, source_with_aws_pending))

    # 3. Exact qualifier 'AWS Cloud Practitioner (course completed, exam pending)' passes
    cv_valid_aws = ResumeContent(
        title="Senior Java Developer",
        summary="Senior Java Developer. AWS Cloud Practitioner (course completed, exam pending).",
        competencies=["Java 8/17"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Built services", rest="in Java.")])],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert in_progress_certification_claims(cv_valid_aws, source_with_aws_pending) == []

    # 4. Unverified JD adjectives ('secured', 'scalable', 'cloud-native') fail the verifier
    cv_adj = ResumeContent(
        title="Senior Java Developer",
        summary="Built secured, scalable and cloud-native REST APIs in Java.",
        competencies=["Java 8/17"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Built services", rest="in Java.")])],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    flagged_adj = unsupported_claim_terms(cv_adj, source_with_aws_pending, "en")
    for adj in ("secure", "scalable", "cloud-native"):
        assert any(f.startswith(adj) for f in flagged_adj)

    # 5. Repeated phrase detection & post-processor deduplication
    dup_text = "Analista de Datos / BI con más de 13 años en tecnología de seguros y servicios financieros y servicios financieros, especializado en SQL."
    cv_dup = ResumeContent(
        title="Analista de Datos / BI",
        summary=dup_text,
        competencies=["SQL"],
        experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Construí ETL", rest="con SSIS.")])],
        tools=["SQL"],
        methodologies=["Agile"],
    )
    assert repeated_phrases(cv_dup) != []
    cleaned = deduplicate_repeated_phrases(dup_text)
    assert "y servicios financieros y servicios financieros" not in cleaned
    assert "tecnología de seguros y servicios financieros, especializado" in cleaned


# --- 13. LinkedIn Canada Toronto/GTA (Hybrid & Onsite) + Enterprise Watchlist & Sobeys Referral ---

def test_linkedin_toronto_queries_watchlist_and_sobeys_referral() -> None:
    from job_assistant.discovery.canada_enterprise import (
        CANADA_ENTERPRISE_WATCHLIST,
        CANADA_LINKEDIN_QUERIES,
        LINKEDIN_TORONTO_LOCATION,
        LINKEDIN_WORK_MODES,
        SOBEYS_PRIORITY_BOOST,
        SOBEYS_REFERRAL_TAG,
        detect_work_mode,
        is_sobeys_company,
    )
    from job_assistant.discovery.unified_search import priority_boost

    assert LINKEDIN_TORONTO_LOCATION == "Toronto, Ontario, Canada"
    assert dict(LINKEDIN_WORK_MODES) == {"3": "Hybrid", "1": "Onsite", "2": "Remote"}
    for required_q in (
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
    ):
        assert required_q in CANADA_LINKEDIN_QUERIES

    watchlist_names = {e.name for e in CANADA_ENTERPRISE_WATCHLIST}
    for company in ("Manulife", "Sun Life", "Canada Life", "Aviva Canada", "RBC", "CIBC", "BMO", "Sobeys"):
        assert company in watchlist_names

    assert is_sobeys_company("Sobeys") is True
    assert is_sobeys_company("Empire Company Limited") is True
    assert SOBEYS_REFERRAL_TAG == "referral: Sobeys friend"
    assert priority_boost("Sobeys") == SOBEYS_PRIORITY_BOOST == 25
    assert priority_boost("Sobeys") > priority_boost("Manulife") == 15

    assert detect_work_mode("Toronto, ON (Hybrid)") == "Hybrid"
    assert detect_work_mode("Mississauga, ON (Onsite)") == "Onsite"
    assert detect_work_mode("Canada (Remote)") == "Remote"


# --- 14. Empty 'de (' Pattern, Single Team-Size ('12 developers'), & Finance/Audit Verifier Block ---

def test_empty_de_paren_team_size_and_finance_audit_claims() -> None:
    from job_assistant.cv.checks import (
        empty_de_paren_patterns,
        inconsistent_team_sizes,
        run_checks,
        unsupported_claim_terms,
    )
    from job_assistant.cv.content import (
        Bullet,
        JobBullets,
        ResumeContent,
        fix_broken_spanish_phrases,
        normalize_team_size,
        without_dash_punctuation,
    )

    source_facts = (
        "13+ years experience in insurance technology. "
        "UST Global August 2021 – July 2026: Reviewed code for a distributed team of 12 developers across 24 sprints. "
        "Implemented a $6M USD insurance platform (iAxis/INSIS) for Zurich Santander across 2 countries."
    )

    # 1. Empty 'de (' pattern detection & fix to 'una plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander'
    broken_es = ResumeContent(
        title="Desarrollador Java Backend",
        summary="Desarrollador Java Backend con más de 13 años en tecnología de seguros y servicios financieros.",
        competencies=["Java 8/17", "Spring Boot"],
        experience=[
            JobBullets(
                job_id="ust",
                bullets=[
                    Bullet(
                        lead="Lideré el desarrollo backend e ingeniería de datos",
                        rest="de la implementación de una plataforma de (iAxis/INSIS) de USD 6 M, coordinando equipos en 2 países.",
                    )
                ],
            )
        ],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert empty_de_paren_patterns(broken_es) == ["de (iAxis/INSIS)"]
    findings_de = run_checks(broken_es, "es", source_facts, "", pages=2)
    assert any("de (" in f.problem and f.severity == "blocker" for f in findings_de)

    fixed_text = fix_broken_spanish_phrases("de la implementación de una plataforma de (iAxis/INSIS) de USD 6 M")
    assert fixed_text == "de la implementación de una plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander"

    fixed_content = without_dash_punctuation(broken_es)
    assert empty_de_paren_patterns(fixed_content) == []
    assert "una plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander" in fixed_content.experience[0].bullets[0].text()

    # 2. Team size consistency: do not mix 12 and 15 in the same resume; prefer '12 developers'
    mixed_teams = ResumeContent(
        title="Senior Java Engineer",
        summary="Senior Java Engineer with 13+ years in insurance technology.",
        competencies=["Java 8/17"],
        experience=[
            JobBullets(
                job_id="ust",
                bullets=[
                    Bullet(
                        lead="Reviewed code and cleared dependencies",
                        rest="for a distributed team of 12 developers working in Java 8 and Java 17 across 24 sprints.",
                    ),
                    Bullet(
                        lead="Mentored 15 developers and analysts",
                        rest="on code quality and Agile practices.",
                    ),
                ],
            )
        ],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert len(inconsistent_team_sizes(mixed_teams)) == 2
    norm_teams = normalize_team_size(mixed_teams)
    assert inconsistent_team_sizes(norm_teams) == []
    assert "12 developers" in norm_teams.all_text()
    assert "15 developers" not in norm_teams.all_text()

    # 3. Verifier blocks finance/audit claims not in facts
    finance_claims = (
        "before the close",
        "audit-ready",
        "internal controls",
        "audit support",
        "month-end",
        "financial close",
    )
    for claim in finance_claims:
        cv_fin = ResumeContent(
            title="Business Systems Analyst",
            summary=f"Analyst supporting data validation and {claim} workflows.",
            competencies=["SQL"],
            experience=[
                JobBullets(
                    job_id="ust",
                    bullets=[Bullet(lead="Reviewed code", rest="for a distributed team of 12 developers.")],
                )
            ],
            tools=["SQL"],
            methodologies=["Agile"],
        )
        flagged = unsupported_claim_terms(cv_fin, source_facts, "en")
        assert claim in flagged, f"Expected {claim!r} to be blocked by unsupported_claim_terms, got {flagged}"
        findings_fin = run_checks(cv_fin, "en", source_facts, "", pages=2)
        assert any(claim in f.problem and f.severity == "blocker" for f in findings_fin)


# --- 15. Duplicated Clause Check, English Words in Spanish Check & Spring Boot Version Removal ---

def test_repeated_clauses_spanish_english_leaks_and_spring_boot_versions() -> None:
    from job_assistant.cv.checks import (
        english_words_in_spanish,
        repeated_clauses,
        run_checks,
        spring_boot_version_qualifier,
    )
    from job_assistant.cv.content import (
        Bullet,
        JobBullets,
        ResumeContent,
        strip_dashes,
        translate_spanish_english_leaks,
        without_dash_punctuation,
    )

    source_facts = (
        "13+ years experience in insurance technology. "
        "UST Global August 2021 – July 2026: Reviewed code for a distributed team of 12 developers across 24 sprints. "
        "Implemented a $6M USD insurance platform (iAxis/INSIS) for Zurich Santander across 2 countries."
    )

    # 1. Repeated sentence/clause across two bullets in the same resume is flagged and deduplicated
    levio_dup = ResumeContent(
        title="Senior Java Engineer",
        summary="Senior Java Engineer with 13+ years in insurance technology.",
        competencies=["Java 8/17", "Spring Boot"],
        experience=[
            JobBullets(
                job_id="ust",
                bullets=[
                    Bullet(
                        lead="Reviewed code and cleared dependencies",
                        rest="for a distributed team of 12 developers working in Java 8 and Java 17 across 24 sprints.",
                    ),
                    Bullet(
                        lead="Led backend and data engineering work",
                        rest="for a $6M USD core insurance platform (iAxis/INSIS) implementation for Zurich Santander, coordinating data engineering and BI teams across 2 countries.",
                    ),
                    Bullet(
                        lead="Mentored developers and analysts",
                        rest="on code quality, technical backlog refinement and Agile engineering practices, coordinating data engineering and BI teams across 2 countries.",
                    ),
                ],
            )
        ],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert repeated_clauses(levio_dup) == ["coordinating data engineering and BI teams across 2 countries"]
    findings_dup = run_checks(levio_dup, "en", source_facts, "", pages=2)
    assert any("Repeated sentence or clause" in f.problem and f.severity == "blocker" for f in findings_dup)

    deduped = without_dash_punctuation(levio_dup)
    assert repeated_clauses(deduped) == []
    assert deduped.experience[0].bullets[2].text() == (
        "Mentored developers and analysts on code quality, technical backlog refinement and Agile engineering practices."
    )

    # 2. Common English words left in Spanish resume ('validation', 'reporting') are flagged and translated
    es_leak = ResumeContent(
        title="Desarrollador Java Backend",
        summary="Desarrollador Java Backend con más de 13 años en tecnología de seguros.",
        competencies=["Gestión de defectos y validation en ambientes DEV, QA y PROD", "Reporting y análisis de datos"],
        experience=[
            JobBullets(
                job_id="ust",
                bullets=[
                    Bullet(
                        lead="Revisé código y destrabé dependencias",
                        rest="de un equipo distribuido de 12 desarrolladores en Java 8 y Java 17 durante 24 sprints.",
                    )
                ],
            )
        ],
        tools=["Java 8/17"],
        methodologies=["Agile"],
    )
    assert set(english_words_in_spanish(es_leak, "es")) == {"validation", "reporting"}
    findings_es = run_checks(es_leak, "es", source_facts, "", pages=2)
    assert any("Untranslated English words in Spanish resume" in f.problem and f.severity == "blocker" for f in findings_es)

    fixed_es = without_dash_punctuation(es_leak)
    assert english_words_in_spanish(fixed_es, "es") == []
    assert "Gestión de defectos y validación en ambientes DEV, QA y PROD" in fixed_es.competencies
    assert translate_spanish_english_leaks("Gestión de defectos y validation en ambientes DEV, QA y PROD") == (
        "Gestión de defectos y validación en ambientes DEV, QA y PROD"
    )

    # 3. Remove '(latest versions)' / '(últimas versiones)' / '(dernières versions)' after Spring Boot in all languages
    sb_bad = ResumeContent(
        title="Senior Java Developer",
        summary="Senior Java Developer building Spring Boot (latest versions) and Spring Boot (últimas versiones) services.",
        competencies=["Spring Boot (dernières versions)"],
        experience=[
            JobBullets(
                job_id="ust",
                bullets=[
                    Bullet(
                        lead="Reviewed code",
                        rest="for a distributed team of 12 developers working in Java 8 and Java 17, Spring Boot (latest versions).",
                    )
                ],
            )
        ],
        tools=["Spring Boot"],
        methodologies=["Agile"],
    )
    assert len(spring_boot_version_qualifier(sb_bad)) == 3
    sb_cleaned = without_dash_punctuation(sb_bad)
    assert spring_boot_version_qualifier(sb_cleaned) == []
    assert "(latest versions)" not in sb_cleaned.all_text()
    assert "(últimas versiones)" not in sb_cleaned.all_text()
    assert "(dernières versions)" not in sb_cleaned.all_text()
    assert strip_dashes("Spring Boot (latest versions) and Spring Boot (últimas versiones)") == "Spring Boot and Spring Boot"


# --- 16. Headline Normalization/Verifier, Core Stack Fit Cap at 55 & Location Eligibility ---

def test_headline_verifier_core_stack_cap_55_and_location_eligibility() -> None:
    from job_assistant.agents.resume_writer import normalize_headline
    from job_assistant.cv.checks import dirty_headline_patterns, run_checks
    from job_assistant.cv.content import Bullet, JobBullets, ResumeContent
    from job_assistant.discovery.remote_global import eligible_remote
    from job_assistant.discovery.sources import Posting
    from job_assistant.profile.candidate import CandidateProfile
    from job_assistant.scoring.fit import score_role_fit

    # 1. Headline normalization & verifier blocker
    assert normalize_headline("DEVELOPER JAVA (Pl, Sr & Spec) | Curitiba", "en") == "Java Developer"
    assert normalize_headline("Backend Java Software Developer Senior", "en") == "Senior Java Backend Developer"
    assert normalize_headline("Développeur Confirmé Java / Springboot H/F", "en") == "Senior Java Backend Developer"
    assert normalize_headline("Java Developer - Workplace Services Engineering", "en") == "Java Developer"
    assert normalize_headline("Java Backend Engineer 100% (f/m/d)", "en") == "Java Backend Developer"
    assert normalize_headline("Sr. Consultant, Java Back End Developer", "en") == "Senior Java Backend Developer"
    assert normalize_headline("Desarrollador Backend Senior Java", "es") == "Desarrollador Java Backend"

    source_facts = "13+ years experience. UST Global August 2021 – July 2026: Reviewed code for 12 developers."
    for bad_title, lang in (
        ("DEVELOPER JAVA (Pl, Sr & Spec)", "en"),
        ("Développeur Confirmé Java / Springboot H/F", "en"),
        ("Java Developer, Workplace Services Engineering", "en"),
        ("Java Developer - Workplace Services Engineering", "en"),
        ("Backend Java Software Developer Senior", "en"),
        ("Java Backend Engineer 100% (f/m/d)", "en"),
        ("Agile Business Analyst", "es"),
    ):
        bad_cv = ResumeContent(
            title=bad_title,
            summary="Developer with 13+ years in insurance technology.",
            competencies=["Java 8/17"],
            experience=[JobBullets(job_id="ust", bullets=[Bullet(lead="Reviewed code", rest="for 12 developers.")])],
            tools=["Java 8/17"],
            methodologies=["Agile"],
        )
        assert dirty_headline_patterns(bad_cv, lang) != [], f"Expected {bad_title!r} ({lang}) to fail dirty_headline_patterns"
        findings = run_checks(bad_cv, lang, source_facts, "", pages=2)
        assert any("Unnormalized headline" in f.problem and f.severity == "blocker" for f in findings)

    # 2. Fit scoring cap at 55 when required core stack is not in facts (Aviva Snowflake/dbt < 60)
    prof = CandidateProfile(
        name="Felipe",
        title="Senior Java Developer",
        years_experience=13,
        skills=["Java 17", "Spring Boot", "Microservices", "REST APIs", "Oracle PL/SQL", "SQL Server", "PostgreSQL", "AWS", "SSIS", "Power BI"],
    )
    aviva = score_role_fit(
        "Data Engineer - Snowflake, dbtCore/Cloud, AWS",
        "Data Engineer at Aviva Canada (Markham). SQL, ETL, Snowflake, dbtCore/Cloud, AWS data pipelines for insurance.",
        prof,
        company="Aviva Canada",
    )
    assert aviva.score <= 55 < 60

    for title, body in (
        ("Senior Scala Backend Engineer", "Build backend services in Scala and Akka with SQL."),
        ("Go Backend Developer", "Build microservices in Golang and PostgreSQL."),
        ("Java Kubernetes Platform Engineer", "Deploy applications with Kubernetes and Helm."),
    ):
        assert score_role_fit(title, body, prof).score <= 55

    # 3. Location eligibility exclusions (Inter, Extia, Spain hybrid, Charles Schwab onsite, CACI Secret Clearance)
    assert not eligible_remote(
        Posting("linkedin", "Inter", "DEVELOPER JAVA (Pl, Sr & Spec)", "Curitiba, Brazil", "https://br.linkedin.com/jobs/view/1", "Buscamos Pessoas Desenvolvedoras Java. Disponibilidade para trabalho presencial.")
    ).eligible
    assert not eligible_remote(
        Posting("linkedin", "Extia", "Développeur Confirmé Java / Springboot H/F", "Montpellier, France", "https://fr.linkedin.com/jobs/view/2", "Télétravail possible (hybride), tickets restaurant, mutuelle haut de gamme.")
    ).eligible
    assert not eligible_remote(
        Posting("linkedin", "NTT DATA", "Desarrollador/a Java back", "Madrid, Spain", "https://es.linkedin.com/jobs/view/3", "Trabajo híbrido y horario flexible. Ubicación: Madrid.")
    ).eligible
    assert not eligible_remote(
        Posting("linkedin", "Charles Schwab", "Java Developer - Workplace Services Engineering", "Austin, TX (Remote)", "https://www.linkedin.com/jobs/view/4", "We fully intend for the selected candidate for this role to work on site in the specified location.")
    ).eligible
    assert not eligible_remote(
        Posting("linkedin", "CACI International Inc", "Senior Java Developer", "Arlington, VA (Remote)", "https://www.linkedin.com/jobs/view/5", "Minimum Clearance Required to Start: Secret. Must have Secret Clearance to be considered.")
    ).eligible


def test_non_java_profile_independence(tmp_path: Path) -> None:
    """Ensure the program works cleanly for a completely different career profile (e.g. Compliance / Risk)."""
    from job_assistant.agents.resume_writer import build_messages, is_java_profile, normalize_headline
    from job_assistant.cv.master import load_master
    from job_assistant.cv.roles import load_roles
    from job_assistant.discovery import canada_enterprise
    from job_assistant.profile.candidate import load_candidate_profile
    from job_assistant.scoring.fit import score_role_fit

    comp_examples = Path(__file__).resolve().parent.parent / "examples" / "compliance"
    for src, dst in (
        ("cv_master.example.toml", "cv_master.toml"),
        ("profile.example.toml", "profile.toml"),
        ("roles.example.toml", "roles.toml"),
    ):
        (tmp_path / dst).write_bytes((comp_examples / src).read_bytes())

    master = load_master(tmp_path, allow_example=True)
    profile = load_candidate_profile(tmp_path, allow_example=True)
    roles = load_roles(tmp_path)

    assert not is_java_profile(master)
    assert normalize_headline("Compliance Analyst (H/F) - FinCrime Team", "en", master=master) == "Compliance Analyst"
    assert normalize_headline("AML Analyst Senior", "en", master=master) == "Senior AML Analyst"
    assert normalize_headline("Senior Risk & Compliance Officer", "en", master=master) == "Senior Risk & Compliance Officer"

    sys_msg, _ = build_messages("We need a Compliance Analyst with AML, KYC, and FINTRAC experience.", master, "en")
    assert "compliance professionals" in sys_msg.content
    assert "13+ years in insurance and financial technology" not in sys_msg.content
    assert "Spring Boot" not in sys_msg.content

    queries = canada_enterprise.queries_for_roles(roles)
    assert "Compliance Analyst" in queries
    assert "Java Developer" not in queries

    fit = score_role_fit(
        "Senior Compliance Analyst - AML & KYC",
        "AML, KYC, enhanced due diligence, transaction monitoring, FINTRAC reporting, internal controls, 5 years experience.",
        profile,
    )
    assert fit.score >= 75


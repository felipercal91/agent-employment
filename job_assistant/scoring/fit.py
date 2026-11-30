"""Explicit, deterministic fit score: posting keywords vs. the candidate's real skills.

No LLM is involved, so the same posting always gets the same score and the reasoning is
inspectable: which technical keywords the posting mentions, which ones the profile covers,
which ones are missing, and whether the requested years of experience are met.

Formula:
    keyword_score = matched / found            (100 if the posting names no known keyword)
    score         = keyword_score - 15 if the posting asks for more years than the profile has
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from job_assistant.profile.candidate import CandidateProfile

YEARS_PENALTY = 15

# Canonical keyword -> aliases (matched case-insensitively as whole tokens).
# Keep canonical names readable: they are shown to the user in "missing" lists.
VOCABULARY: dict[str, list[str]] = {
    "Java": ["java", "java 8", "java 11", "java 17", "java 21", "jdk"],
    "Spring Boot": ["spring boot", "springboot"],
    "Spring": ["spring framework", "spring mvc", "spring cloud", "spring data", "spring security"],
    "Microservices": ["microservices", "microservice", "micro-services", "microservicios"],
    "REST APIs": ["rest", "restful", "rest api", "rest apis", "api rest"],
    "GraphQL": ["graphql"],
    "gRPC": ["grpc"],
    "Kafka": ["kafka", "apache kafka"],
    "RabbitMQ": ["rabbitmq"],
    "JMS": ["jms", "ibm mq", "activemq"],
    "Hibernate/JPA": ["hibernate", "jpa"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "Oracle": ["oracle", "pl/sql"],
    "MySQL": ["mysql"],
    "SQL Server": ["sql server", "mssql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Cassandra": ["cassandra"],
    "Elasticsearch": ["elasticsearch", "elastic search", "opensearch"],
    "Docker": ["docker", "containers", "containerization"],
    "Kubernetes": ["kubernetes", "k8s", "openshift", "aks", "eks", "gke"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "ci-cd", "continuous integration", "continuous delivery"],
    "Jenkins": ["jenkins"],
    "GitHub Actions": ["github actions"],
    "GitLab CI": ["gitlab ci", "gitlab-ci"],
    "Git": ["git"],
    "Maven": ["maven"],
    "Gradle": ["gradle"],
    "JUnit": ["junit"],
    "Mockito": ["mockito"],
    "TDD": ["tdd", "test-driven", "test driven"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "Python": ["python"],
    "Go": ["golang"],
    "C#/.NET": ["c#", ".net", "dotnet"],
    "JavaScript": ["javascript"],
    "TypeScript": ["typescript"],
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular"],
    "Node.js": ["node.js", "nodejs"],
    "Linux": ["linux", "unix"],
    "OAuth2/OIDC": ["oauth", "oauth2", "openid connect", "oidc", "jwt"],
    "Event-driven architecture": ["event-driven", "event driven", "event sourcing", "cqrs"],
    "Distributed systems": ["distributed systems"],
    "Observability": ["observability", "prometheus", "grafana", "datadog", "splunk", "new relic"],
    "Agile/Scrum": ["agile", "scrum", "kanban"],
    "LLM/GenAI": ["llm", "llms", "genai", "generative ai", "langchain", "rag"],
    "Machine learning": ["machine learning"],
}

# Compliance / risk / regulatory vocabulary. Always active, for every profile: it lets the
# "technologies not in your facts" check catch an invented regulation, tool or certification in
# a compliance CV exactly as it catches an invented framework in a developer CV.
COMPLIANCE_VOCABULARY: dict[str, list[str]] = {
    "AML": ["aml", "anti-money laundering", "anti money laundering", "money laundering",
            "lutte contre le blanchiment", "blanchiment d'argent", "lcbc"],
    "KYC": ["kyc", "know your customer", "connaissance du client"],
    "CDD/EDD": ["cdd", "edd", "customer due diligence", "enhanced due diligence", "due diligence"],
    "Sanctions screening": ["sanctions", "sanctions screening", "ofac", "watchlist", "watch list"],
    "Transaction monitoring": ["transaction monitoring", "surveillance des transactions"],
    "Suspicious transaction reporting": ["str", "sar", "suspicious transaction", "suspicious activity"],
    "FINTRAC": ["fintrac", "cetrf"],
    "PCMLTFA": ["pcmltfa", "lrpcfat"],
    "OSFI": ["osfi", "bsif"],
    "Regulatory reporting": ["regulatory reporting", "regulatory filings", "déclarations réglementaires"],
    "Regulatory change management": ["regulatory change", "regulatory horizon"],
    "Privacy / data protection": ["pipeda", "gdpr", "privacy", "data protection", "loi 25", "law 25",
                                  "protection des renseignements"],
    "SOX / internal controls": ["sox", "sarbanes-oxley", "internal controls", "internal control",
                                "contrôles internes"],
    "Basel": ["basel", "bâle"],
    "FATCA/CRS": ["fatca", "crs"],
    "Anti-bribery": ["fcpa", "cfpoa", "anti-bribery", "anti-corruption", "abac"],
    "Fraud prevention": ["fraud prevention", "fraud detection", "financial crime", "financial crimes",
                         "criminalité financière"],
    "Internal audit": ["internal audit", "audit interne", "audit"],
    "Risk assessment": ["risk assessment", "risk assessments", "risk-based approach", "évaluation des risques"],
    "Third-party risk": ["third-party risk", "third party risk", "vendor risk", "risque tiers"],
    "Operational risk": ["operational risk", "risque opérationnel"],
    "Policy & procedures": ["policies and procedures", "policy development", "politiques et procédures"],
    "Investigations": ["investigations", "enquêtes"],
    "Complaints handling": ["complaints handling", "complaint management", "gestion des plaintes"],
    "ISO 27001 / SOC 2": ["iso 27001", "soc 2", "soc2"],
    "Actimize": ["actimize"],
    "FircoSoft": ["fircosoft", "firco"],
    "World-Check": ["world-check", "worldcheck", "world check"],
    "LexisNexis": ["lexisnexis", "lexis nexis", "bridger"],
    "GRC tools": ["archer", "servicenow grc", "metricstream", "onetrust", "grc"],
    # Certifications: a CV must never claim one that is not in the candidate's facts.
    "PMP": ["pmp"],
    "CAMS": ["cams"],
    "CFE": ["cfe"],
    "CRCM": ["crcm"],
    "CIPP": ["cipp", "cipp/c"],
    "FRM": ["frm"],
    "CISA": ["cisa"],
    "CISSP": ["cissp"],
    "CPA": ["cpa"],
    "CFA": ["cfa"],
}
VOCABULARY.update(COMPLIANCE_VOCABULARY)

_TOKEN =r"(?<![\w.#+-]){}(?![\w#+-]|\.\w)"
_PATTERNS: dict[str, re.Pattern[str]] = {
    canonical: re.compile(
        "|".join(_TOKEN.format(re.escape(alias)) for alias in sorted(aliases, key=len, reverse=True)),
        re.IGNORECASE,
    )
    for canonical, aliases in VOCABULARY.items()
}

_YEARS = re.compile(
    r"(?<!\d)(\d{1,2})(?!\d)\s*\+?\s*(?:-|to|à)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?|ans|años)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FitResult:
    score: int  # 0-100
    found: list[str]  # canonical keywords mentioned by the posting
    matched: list[str]
    missing: list[str]
    years_required: int | None
    years_ok: bool


def extract_keywords(text: str) -> list[str]:
    return [canonical for canonical, pattern in _PATTERNS.items() if pattern.search(text)]


def extract_years_required(text: str) -> int | None:
    """Largest plausible 'N years' figure in the posting (capped to avoid company-age noise)."""
    values = [int(m.group(1)) for m in _YEARS.finditer(text)]
    values = [v for v in values if 1 <= v <= 20]
    return max(values) if values else None


def profile_keywords(profile: CandidateProfile) -> set[str]:
    """Canonical keywords covered by the profile's skills (skills are matched via the vocabulary)."""
    return set(extract_keywords("\n".join(profile.skills)))


def score_fit(posting_text: str, profile: CandidateProfile) -> FitResult:
    found = extract_keywords(posting_text)
    have = profile_keywords(profile)
    matched = [k for k in found if k in have]
    missing = [k for k in found if k not in have]

    keyword_score = 100.0 if not found else 100.0 * len(matched) / len(found)
    years_required = extract_years_required(posting_text)
    years_ok = years_required is None or profile.years_experience >= years_required
    score = keyword_score - (0 if years_ok else YEARS_PENALTY)

    return FitResult(
        score=max(0, round(score)),
        found=found,
        matched=matched,
        missing=missing,
        years_required=years_required,
        years_ok=years_ok,
    )


# --- Domain & role-accuracy fit adjustments (penalties & boosts) ---

_PENALTY_PATTERNS: tuple[tuple[str, int, re.Pattern[str]], ...] = (
    (
        "edtech_solutions",
        35,
        re.compile(
            r"\b(?:brightspace|edtech|learning\s+management\s+system|solutions\s+consultant\s*[-–—]\s*education|"
            r"higher\s+education\s+institution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "french_bi_architecture",
        35,
        re.compile(
            r"architecture\s+d['’]intelligence\s+d['’]affaires|architecte\s+en\s+intelligence|"
            r"conseiller\.?[èe]re\s+en\s+architecture",
            re.IGNORECASE,
        ),
    ),
    (
        "presales",
        30,
        re.compile(
            r"\b(?:pre-?sales|sales\s+presentations|support\s+the\s+sales\s+process|sales\s+opportunities|"
            r"product\s+demonstrations\s+before)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "customer_success",
        30,
        re.compile(
            r"\b(?:customer\s+success|customer\s+support\s*&\s*product|help\s+center\s+articles|"
            r"front-desk\s+check-in|zendesk|intercom)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "product_management",
        25,
        re.compile(r"\b(?:product\s+manager|product\s+management|director\s+of\s+product)\b", re.IGNORECASE),
    ),
    (
        "qa_automation_core",
        35,
        re.compile(
            r"\b(?:qa\s+automation|test\s+automation\s+engineer|qa\s+automatizador|"
            r"selenium|cypress|playwright|katalon|testng|appium|sdet)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "devops_k8s_core",
        20,
        re.compile(
            r"\b(?:devops\s+engineer|site\s+reliability|sre|kubernetes|k8s|terraform|argocd|helm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "frontend_core",
        20,
        re.compile(
            r"\b(?:front[- ]?end\s+(?:developer|engineer)|react\.?js|angular(?:js)?|vue\.?js|"
            r"html5,\s*css3,\s*javascript)\b",
            re.IGNORECASE,
        ),
    ),
)

_BOOST_JAVA_SPRING_RE = re.compile(
    r"\b(?:java\s*(?:8|11|17|21)?\b.*?\bspring\s*boot\b|\bspring\s*boot\b.*?\bjava\b)",
    re.IGNORECASE | re.DOTALL,
)
_BOOST_JAVA_RE = re.compile(r"\b(?:java\s+(?:developer|engineer|backend)|desarrollador\s+java)\b", re.IGNORECASE)
_BOOST_ORACLE_SQL_RE = re.compile(
    r"\b(?:oracle|pl/sql|explain\s+plan|sql\s+server|postgresql|query\s+(?:tuning|optimization))\b",
    re.IGNORECASE,
)
_BOOST_APP_SUPPORT_RE = re.compile(
    r"\b(?:application\s+support|production\s+support|soporte\s+de\s+aplicaciones|soporte\s+productivo|"
    r"l2/l3|l2\s+support|l3\s+support|incident\s+management|root\s+cause\s+analysis)\b",
    re.IGNORECASE,
)
_BOOST_BSA_BA_RE = re.compile(
    r"\b(?:business\s+systems\s+analyst|systems\s+analyst|functional\s+analyst|business\s+analyst|"
    r"analista\s+de\s+sistemas|analista\s+funcional|analista\s+de\s+negocios)\b",
    re.IGNORECASE,
)
_BOOST_INSURANCE_FINANCE_DOMAIN_RE = re.compile(
    r"\b(?:insurance|insurer|p&c|claims|policy\s+administration|underwriting|seguros|siniestros|"
    r"banking|financial\s+services|fintech|banca|payments)\b",
    re.IGNORECASE,
)
_BOOST_DATA_BI_RE = re.compile(
    r"\b(?:ssis|power\s+bi|etl|data\s+migration|data\s+analyst|bi\s+(?:analyst|developer)|"
    r"analista\s+de\s+datos|analista\s+bi)\b",
    re.IGNORECASE,
)
_BOOST_IMPLEMENTATION_INSURANCE_RE = re.compile(
    r"\b(?:implementation\s+(?:consultant|specialist)|solutions?\s+consultant|consultor\s+de\s+implementaci[óo]n)\b",
    re.IGNORECASE,
)

# Required core stack technologies absent from the candidate's real facts -> cap fit score at 55 (< 60).
_UNSUPPORTED_CORE_STACK_TITLE_RE = re.compile(
    r"\b(?:snowflake|dbt(?:core|cloud)?|kubernetes|k8s|golang|\bgo\b|scala|spark|pyspark|databricks|"
    r"terraform|ruby|rails|rust|php|laravel|python|django|flask|fastapi|c#|\.net|dotnet|angular|vue|"
    r"bigquery|redshift|c\+\+|data\s+center|controls\s+engineer)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_CORE_STACK_BODY_RE = re.compile(
    r"\b(?:snowflake|dbt(?:core|cloud)?|\bdbt\b|golang|scala|ruby\s+on\s+rails|php\s+laravel|"
    r"framework\s+laravel|databricks|pyspark|kubernetes|k8s|\.net\s+framework|entity\s+framework|dapper)\b",
    re.IGNORECASE,
)


def score_role_fit(title: str, text: str, profile: CandidateProfile, company: str = "") -> FitResult:
    """Deterministic fit score incorporating domain/role penalties and core-experience boosts.

    Caps fit at 55 whenever the posting's required core stack (e.g. Snowflake, dbt, Kubernetes, Go, Scala)
    is not present in the candidate's profile skills.
    """
    blob = f"{title}\n{company}\n{text or ''}"
    base = score_fit(blob, profile)
    prof_text = " ".join(profile.skills).lower()
    is_java_prof = "java" in prof_text or "java" in (profile.title or "").lower()

    # When a posting mentions no technical keywords at all, start at 55 instead of 100 so generic
    # non-technical postings don't get an automatic 100%.
    raw_score = 55 if not base.found else base.score

    penalty = 0
    for _name, pts, pat in _PENALTY_PATTERNS:
        if pat.search(blob):
            penalty += pts

    boost = 0
    if is_java_prof:
        if _BOOST_JAVA_SPRING_RE.search(blob):
            boost += 18
        elif _BOOST_JAVA_RE.search(blob):
            boost += 12

        if _BOOST_ORACLE_SQL_RE.search(blob):
            boost += 12

        if _BOOST_APP_SUPPORT_RE.search(blob):
            boost += 14

        if _BOOST_BSA_BA_RE.search(blob):
            boost += 12
            if _BOOST_INSURANCE_FINANCE_DOMAIN_RE.search(blob):
                boost += 10
        elif _BOOST_INSURANCE_FINANCE_DOMAIN_RE.search(blob):
            boost += 8

        if _BOOST_DATA_BI_RE.search(blob):
            boost += 12

        if _BOOST_IMPLEMENTATION_INSURANCE_RE.search(title or "") and _BOOST_INSURANCE_FINANCE_DOMAIN_RE.search(blob):
            boost += 15
    else:
        # Generic profile boost: reward postings whose title or domain matches the candidate's target title & skills
        title_low = (title or "").lower()
        target_tokens = [
            w for w in re.findall(r"[a-zA-ZÀ-ÿ]{3,}", (profile.title or "").lower())
            if w not in {"senior", "junior", "lead", "the", "and", "for", "with"}
        ]
        if target_tokens and any(tok in title_low for tok in target_tokens):
            boost += 15
        if _BOOST_INSURANCE_FINANCE_DOMAIN_RE.search(blob):
            boost += 8

    final_score = max(0, min(100, raw_score + boost - penalty))

    # Cap fit at 55 if the posting's required core stack is not in the candidate's facts
    has_unsupported_core = False
    m_title = _UNSUPPORTED_CORE_STACK_TITLE_RE.search(title or "")
    if m_title and m_title.group(0).lower() not in prof_text:
        has_unsupported_core = True
    elif is_java_prof:
        m_body = _UNSUPPORTED_CORE_STACK_BODY_RE.search(text or "")
        if m_body and m_body.group(0).lower() not in prof_text:
            has_unsupported_core = True

    if has_unsupported_core:
        final_score = min(final_score, 55)

    return FitResult(
        score=final_score,
        found=base.found,
        matched=base.matched,
        missing=base.missing,
        years_required=base.years_required,
        years_ok=base.years_ok,
    )

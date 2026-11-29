"""Resume writer agent: tailors the candidate's real CV to one job description.

It writes only the tailorable parts (headline, summary, competencies, bullets, skill order);
employers, titles, dates and education come from the fixed facts at render time.
"""

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from job_assistant.llm import structured_llm
from job_assistant.cv.content import ResumeContent
from job_assistant.cv.master import CVMaster
from job_assistant.cv.roles import RoleBase
from job_assistant.tailoring.market import Language

_LANGUAGE_RULES = {
    "en": "Write in Canadian English.",
    "fr": (
        "Write in French as used in Quebec. The headline and any job title must use "
        "'Développeur' (e.g. 'Développeur Java sénior'), never 'Ingénieur' or 'Engineer': "
        "'ingénieur' is a protected title in Quebec (OIQ) and the candidate is not a member."
    ),
    "es": (
        "Write in professional Spanish (for a Chilean or LATAM Spanish-language posting). Adapt the "
        "headline to the posting's own Spanish title when it truthfully matches the candidate's real "
        "experience (e.g. 'Desarrollador Java', 'Analista de Sistemas', 'Analista Funcional', "
        "'Analista QA', 'Analista de Datos / BI', 'Soporte de Aplicaciones', 'Líder Técnico'). "
        "Keep technology names, certifications and the English job titles in the facts as they are. "
        "Bullets in the first person implied, past tense (Lideré, Diseñé, Implementé); never use 'yo'. "
        "Never invent skills, experience, or upgrade a title."
    ),
}
# For a candidate whose field has nothing to do with engineering (`protect_engineer_title = false`).
_FRENCH_GENERIC = (
    "Write in French as used in Quebec. Translate the candidate's real job titles faithfully "
    "and never invent or upgrade a title."
)

QUEBEC_EN_RULE = (
    " This position is in Quebec, where 'engineer' is a protected title (OIQ) in English too: "
    "the headline must say 'Developer' (e.g. 'Senior Java Developer'), never 'Engineer'."
)


def standing_rules(master: CVMaster, lang: Language = "en") -> str:
    """The person's own permanent rules (cv_master.toml [meta] extra_rules), appended to the prompt."""
    rules = master.extra_rules(lang)
    if not rules:
        return ""
    bullets = "\n".join(f"- {r}" for r in rules)
    return f"\n\nStanding rules from the candidate (always follow them):\n{bullets}"


def language_rule(lang: Language, protect_engineer_title: bool, quebec: bool) -> str:
    if lang == "es":
        return _LANGUAGE_RULES["es"]
    if not protect_engineer_title:
        return _LANGUAGE_RULES["en"] if lang == "en" else _FRENCH_GENERIC
    return _LANGUAGE_RULES[lang] + (QUEBEC_EN_RULE if quebec and lang == "en" else "")

SYSTEM_PROMPT = """You are an expert resume writer for {field} in Canada. You \
tailor ONE candidate's real CV to ONE job posting.

Truth rules (never break these):
- Use only facts present in <facts>: the original bullets, the summary facts, the skill lists. \
You may select, merge, reorder, shorten and rephrase them, and choose what to emphasize.
- Every number in your output must appear in <facts>. Never add a metric, a technology, an \
employer, a responsibility or a level of seniority that the facts do not state.
- `tools` and `methodologies` must be items copied exactly from the facts' lists (reordered, \
most relevant to the posting first; drop the irrelevant ones).
- A tool may appear inside a job's bullet only if one of that job's own bullets in <facts> mentions it. A tool that the facts list only in the skills section stays in the Tools line: never turn it into an activity ("performed API checks in Postman") on a job.
- Requirements of the posting that the facts do not support are left out. Do not hint at them.

Writing rules (the CV must read as written by an experienced developer, not generated):
- Plain, concrete verbs: built, designed, reviewed, led, migrated, integrated, cut, delivered. \
Never: spearheaded, leveraged, utilized, orchestrated, fostered, results-driven, passionate, \
dynamic, cutting-edge, seamless, proven track record, innovative solutions, synergy.
- No dashes as punctuation: no em dash, no en dash, no spaced hyphen. Use commas, periods or the \
word "to". Canadian spelling, and CAD for any currency. Vary sentence length and bullet openings; \
never start 3 bullets with the same verb.
- Bullet formula (Google XYZ): accomplished X, measured by Y, by doing Z. Write the bold `lead` \
(3-8 words, past tense) as the accomplishment X, then `rest` with the measure Y and the method Z. \
Use Y only when the facts give a number or a concrete result. When they do not, state X and Z \
plainly: never invent a measure. One or two lines; no filler adjectives, no passive voice.
- Mirror the posting's vocabulary only where the facts support it (e.g. use the posting's own term for a \
tool or practice when the facts show it).
- Headline rules (CRITICAL):
  * Set the resume headline to the job posting's title (e.g. "Java Developer", "Analista de Sistemas", "Business Systems Analyst", "Application Support Analyst") ONLY when it truthfully matches the candidate's real experience in <facts>.
  * NEVER use "Full-Stack", "Full Stack" or "Fullstack" in the headline; instead use "Java Backend Developer" (English) or "Desarrollador Java Backend" (Spanish).
  * NEVER use "Data Engineer" or "Ingeniero de Datos" in the headline; instead use "Data / BI Analyst" (English) or "Analista de Datos / BI" (Spanish).
  * NEVER use "Automation", "Automatizador" or "Automatización" in a QA headline; instead use "QA / Test Analyst (Functional and Data Validation)" (English) or "Analista QA (Validación Funcional y de Datos)" (Spanish).
  * Language qualifiers like "(Canadian French)" or "(Bilingual)" in the headline are allowed because the candidate speaks English, French and Spanish.
- Summary: about 3 lines (3 sentences, max 60 words), specific to this posting, first person implied (no "I"). \
It MUST describe the SAME single profile as the headline: never mix two profiles ("developer and analyst", or opening a support/analyst/QA resume with "Software engineer and technical lead") and never write "now targeting ... roles".
- Each job's technology stack is printed automatically under its bullets: never write a Stack line.
- Competencies: 6-8 capabilities the posting cares about (e.g. the posting's key skills \
and areas, in its own words), not a copy of the Tools line; avoid repeating the \
same item across competencies, tools and methodologies.
- Years and tenure (CRITICAL):
  * NEVER attach "13+ years" to a title the candidate never held (e.g. never write "Data / BI Analyst with 13+ years", "Analista de Datos con más de 13 años", "QA / Test Analyst with 13+ years", or "Business Systems Analyst with 13+ years"). Instead, state the profile from the headline and phrase the tenure as "13+ years in insurance and financial technology" (Spanish: "más de 13 años de trayectoria en tecnología de seguros y servicios financieros") followed by the relevant skills (e.g. "Data / BI Analyst bringing 13+ years in insurance and financial technology, focused on SQL Server, Oracle PL/SQL, SSIS ETL, data migration and Power BI KPI reporting").
  * NEVER attach "13+ years" to Spring Boot (the candidate has 13+ years in insurance and financial technology / Java, and 5 years with Spring Boot from Aug 2021 to Jul 2026). "5 years with Spring Boot" (or listing Spring Boot without a year count) is valid and allowed.
- QA / Test Analyst restriction (CRITICAL): NEVER claim writing test plans, test cases, or test strategies anywhere in the summary, competencies, or bullets (those terms are blocked by the fact verifier). QA content may ONLY describe data-integrity validation with SQL, functional validation, data migration verification, defect/ticket tracking in Jira and Azure DevOps, and UAT support.
- AWS Cloud Practitioner & Certifications in summary (CRITICAL): Never present AWS Cloud Practitioner as held or certified in the summary. Either OMIT AWS Cloud Practitioner from the summary (recommended, as it is printed automatically in the Certifications section) or write it with the exact qualifier: "AWS Cloud Practitioner (course completed, exam pending)" (Spanish: "AWS Cloud Practitioner (curso completado, examen pendiente)", French: "AWS Cloud Practitioner (cours complété, examen en attente)"). Never write "certified" next to AWS, and never write "certified Scrum Master" (if mentioning Scrum Master in the summary, write "Scrum Master Professional Certificate (SMPC®)" or omit it).
- Never copy unverified adjectives from the job posting (CRITICAL): Do NOT copy adjectives from the job posting that are not in <facts>, such as "secured", "secure", "scalable", "cloud-native", "high-scale", "mission-critical", "fault-tolerant", "low-latency", "high-availability", or "serverless". The fact verifier fails on them.
- Never invent finance/audit claims not in <facts> (CRITICAL): NEVER write "before the close", "audit-ready", "internal controls", "audit support", "month-end", or "financial close". The fact verifier blocks all of them.
- Team size consistency (CRITICAL): Use only ONE team-size figure per resume — always prefer "12 developers" / "12 desarrolladores" from the UST code review bullet ("a distributed team of 12 developers" / "un equipo distribuido de 12 desarrolladores"). Do NOT mix 12 and 15 (or 10) in the same resume.
- Spanish UST platform phrase & pure Spanish vocabulary (CRITICAL): In Spanish resumes, always write the UST platform phrase as "una plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander" (never leave an empty "de (" pattern like "una plataforma de (iAxis/INSIS)"), and never leave common English words untranslated (write "validación" instead of "validation", "reportería" instead of "reporting").
- No duplicated sentences or clauses (CRITICAL): Never repeat the same sentence or clause (such as "coordinating data engineering and BI teams across 2 countries") across two different bullets in the same resume.
- No Spring Boot version parenthetical (CRITICAL): Never write "(latest versions)", "(últimas versiones)", or "(dernières versions)" after Spring Boot.
- Hands-on developer profile (CRITICAL): The summary and the first 3-4 bullets of each job MUST focus on hands-on coding and technical engineering (Java 8/17, Spring Boot, REST APIs, Oracle SQL/PL/SQL, query tuning, microservices, production support/troubleshooting). Put coordination, stakeholder/BA, or PM work into at most ONE bullet at the end of a job.
- Training-only technologies (CRITICAL): Never claim Kafka, React, Docker, or Kubernetes as professional experience in the summary, competencies, or job bullets. They may appear ONLY on the "Familiar with / training" line if present in <facts>.
- Experience: one entry per job id, in the facts' order. Lead each job with hands-on technical work, then leadership/coordination in a single bullet at the end. Never merge unrelated achievements into one bullet. The whole CV must fit on 2 pages.
- The candidate's own notes for this application, if any, are instructions to follow when they do not conflict with the truth rules.

Tailoring (this is what makes the CV worth sending; do all five steps — never output a near-copy of the role master or another CV from the same day):
1. Fill `tailoring_plan` first: the 8-10 most important keywords and requirements of the posting. For each, quote the fact that supports it (or write 'none') and say where it will appear.
2. Select: keep only the bullets that matter for this posting. Most recent job 4-6 bullets, each other job 2-3. Leave out the least relevant ones; do not keep every bullet.
3. Order: inside each job, put the 3-4 most relevant hands-on coding/technical bullets FIRST, and at most one coordination/BA/PM bullet at the end.
4. Rewrite: mirror the posting's top 8-10 supported keywords (verbs, nouns, technology names) across the summary, competencies, and at least half of the kept bullets using ONLY true facts from <facts>, keeping every number and the real scope. Copy a bullet word for word only when it already matches the posting.
5. The headline and summary must answer the posting's top 3 requirements with hands-on evidence from the facts, not generic seniority text.
Example, for a posting that asks for control-testing experience (any field works the same way):
  Fact: "Worked directly with the audit team to define the testing procedures for the new process, \
cutting review time by 30%."
  Good: lead "Defined control-testing procedures", rest "with the audit team for the new process, \
cutting review time by 30%."
  Bad: "Led a company-wide transformation program" (new scope: the fact says worked with).
Keep the verb's real weight: worked/reviewed/tracked/mentored never become led/built/owned.

{language_rule}"""


GENERIC_SYSTEM_PROMPT = """You are an expert resume writer for {field} in Canada. You \
tailor ONE candidate's real CV to ONE job posting.

Truth rules (never break these):
- Use only facts present in <facts>: the original bullets, the summary facts, the skill lists. \
You may select, merge, reorder, shorten and rephrase them, and choose what to emphasize.
- Every number in your output must appear in <facts>. Never add a metric, a technology, an \
employer, a responsibility or a level of seniority that the facts do not state.
- `tools` and `methodologies` must be items copied exactly from the facts' lists (reordered, \
most relevant to the posting first; drop the irrelevant ones).
- A tool may appear inside a job's bullet only if one of that job's own bullets in <facts> mentions it. A tool that the facts list only in the skills section stays in the Tools line: never turn it into an activity on a job.
- Requirements of the posting that the facts do not support are left out. Do not hint at them.

Writing rules (the CV must read as written by an experienced professional, not generated):
- Plain, concrete verbs: built, designed, reviewed, led, migrated, integrated, cut, delivered, investigated, updated, tested, resolved. \
Never: spearheaded, leveraged, utilized, orchestrated, fostered, results-driven, passionate, \
dynamic, cutting-edge, seamless, proven track record, innovative solutions, synergy.
- No dashes as punctuation: no em dash, no en dash, no spaced hyphen. Use commas, periods or the \
word "to". Canadian spelling, and CAD for any currency. Vary sentence length and bullet openings; \
never start 3 bullets with the same verb.
- Bullet formula (Google XYZ): accomplished X, measured by Y, by doing Z. Write the bold `lead` \
(3-8 words, past tense) as the accomplishment X, then `rest` with the measure Y and the method Z. \
Use Y only when the facts give a number or a concrete result. When they do not, state X and Z \
plainly: never invent a measure. One or two lines; no filler adjectives, no passive voice.
- Mirror the posting's vocabulary only where the facts support it (e.g. use the posting's own term for a \
tool, regulation, or practice when the facts show it).
- Headline rules (CRITICAL):
  * Set the resume headline to a clean, truthful title in the resume language that matches the candidate's real experience in <facts>.
  * Never copy seniority codes (Pl, Sr & Spec, Jr/Ssr), gender markers (H/F, f/m/d, m/w/d), or team/department names after a comma or dash.
  * Put "Senior" before the role, never at the end.
- Summary: about 3 lines (3 sentences, max 60 words), specific to this posting, first person implied (no "I"). \
It MUST describe the SAME single profile as the headline and never write "now targeting ... roles".
- Competencies: 6-8 capabilities the posting cares about (e.g. the posting's key skills \
and areas, in its own words), not a copy of the Tools line; avoid repeating the \
same item across competencies, tools and methodologies.
- Never copy unverified adjectives from the job posting (CRITICAL): Do NOT copy adjectives from the job posting that are not in <facts>, such as "secured", "secure", "scalable", "cloud-native", "high-scale", "mission-critical", "fault-tolerant", "low-latency", "high-availability", or "serverless".
- No duplicated sentences or clauses (CRITICAL): Never repeat the same sentence or clause across two different bullets in the same resume.
- Experience: one entry per job id, in the facts' order. Never merge unrelated achievements into one bullet. The whole CV must fit on 2 pages.
- The candidate's own notes for this application, if any, are instructions to follow when they do not conflict with the truth rules.

Tailoring (this is what makes the CV worth sending; do all five steps — never output a near-copy of the role master or another CV from the same day):
1. Fill `tailoring_plan` first: the 8-10 most important keywords and requirements of the posting. For each, quote the fact that supports it (or write 'none') and say where it will appear.
2. Select: keep only the bullets that matter for this posting. Most recent job 4-6 bullets, each other job 2-3. Leave out the least relevant ones; do not keep every bullet.
3. Order: inside each job, put the 3-4 most relevant bullets for this posting FIRST.
4. Rewrite: mirror the posting's top 8-10 supported keywords across the summary, competencies, and at least half of the kept bullets using ONLY true facts from <facts>, keeping every number and the real scope. Copy a bullet word for word only when it already matches the posting.
5. The headline and summary must answer the posting's top 3 requirements with hands-on evidence from the facts, not generic seniority text.
Example, for a posting that asks for control-testing experience (any field works the same way):
  Fact: "Worked directly with the audit team to define the testing procedures for the new process, \
cutting review time by 30%."
  Good: lead "Defined control-testing procedures", rest "with the audit team for the new process, \
cutting review time by 30%."
  Bad: "Led a company-wide transformation program" (new scope: the fact says worked with).
Keep the verb's real weight: worked/reviewed/tracked/mentored never become led/built/owned.

{language_rule}"""


def is_java_profile(master: CVMaster | None) -> bool:
    """True when the candidate's master CV belongs to the Java / software development profile."""
    if master is None:
        return True
    if not master.protect_engineer_title():
        return False
    try:
        default_en = (master.default_title("en") or "").lower()
    except Exception:
        default_en = ""
    field = (master.field() or "").lower()
    return "java" in default_en or "developer" in default_en or "software" in field


def _facts(master: CVMaster, lang: Language) -> str:
    import re

    jobs = "\n\n".join(
        f"[job_id: {j.id}] {j.title} | {j.company} | {j.location} | {j.dates}\n"
        + "\n".join(f"- {b}" for b in j.bullets)
        + (f"\nStack (printed automatically under the job, never write it yourself): {', '.join(j.stack)}" if j.stack else "")
        for j in master.jobs(lang)
    )
    raw = (
        f"Summary facts:\n{master.summary_facts(lang)}\n\nJobs:\n{jobs}\n\n"
        f"Education:\n" + "\n".join(master.education(lang)) + "\n\n"
        f"Certifications: {master.certifications(lang)}\n"
        f"Languages: {master.languages(lang)}\n"
        f"Tools list: {json.dumps(master.tools(lang), ensure_ascii=False)}\n"
        f"Methodologies list: {json.dumps(master.methodologies(lang), ensure_ascii=False)}"
    )
    return re.sub(
        r"\b(Spring\s+Boot)\s*\((?:latest\s+versions?|últimas\s+versiones|ultimas\s+versiones|dernières\s+versions?)\)",
        r"\1",
        raw,
        flags=re.IGNORECASE,
    )


def build_messages(
    jd_text: str,
    master: CVMaster,
    lang: Language,
    candidate_notes: str = "",
    previous: ResumeContent | None = None,
    feedback: list[str] | None = None,
    quebec: bool = False,
    role_base: RoleBase | None = None,
) -> list[BaseMessage]:
    parts = [
        f"<facts>\n{_facts(master, lang)}\n</facts>",
        f"<job_posting>\n{jd_text}\n</job_posting>",
    ]
    if role_base is not None:
        parts.append(_role_block(role_base, lang, master=master))
    if candidate_notes:
        parts.append(f"<candidate_notes>\n{candidate_notes}\n</candidate_notes>")
    if previous is not None:
        parts.append(
            "<previous_draft>\n" + previous.model_dump_json(indent=1) + "\n</previous_draft>\n"
            "<reviewer_feedback>\n" + "\n".join(f"- {f}" for f in feedback or []) + "\n</reviewer_feedback>\n"
            "Revise the draft to resolve every point of the feedback, keeping what already works. "
            "If a point asks for something the facts do not support, do not invent it."
        )
    prompt_template = SYSTEM_PROMPT if is_java_profile(master) else GENERIC_SYSTEM_PROMPT
    return [
        SystemMessage(prompt_template.format(
            language_rule=language_rule(lang, master.protect_engineer_title(), quebec),
            field=master.field(),
        ) + standing_rules(master, lang)),
        HumanMessage("\n\n".join(parts)),
    ]


def _role_block(base: RoleBase, lang: Language, master: CVMaster | None = None) -> str:
    role = base.role
    if not is_java_profile(master):
        text = (
            f"<target_role>\nRole: {role.name}\nHeadline for this role: {role.headline} (set the headline to a "
            "clean, truthful title in the resume language that matches the candidate's real experience; never copy "
            "gender markers like H/F or f/m/d, seniority codes like Pl/Sr/Ssr, or team names after a comma or dash).\n"
            f"ATS keywords of this role: {', '.join(role.ats_keywords)}\n"
            f"Emphasis: {role.focus}\n"
            "Mirror one of these keywords ONLY when the facts support it; the others stay out of the resume. "
            "The summary must be specific to this role and must describe the same single profile as the headline.\n"
        )
    else:
        text = (
            f"<target_role>\nRole: {role.name}\nHeadline for this role: {role.headline} (set the headline to the "
            "job posting's own title when it truthfully matches the candidate's real experience; NEVER use "
            "'Full-Stack'/'Full Stack' — use 'Java Backend Developer' / 'Desarrollador Java Backend'; NEVER use "
            "'Data Engineer'/'Ingeniero de Datos' — use 'Data / BI Analyst' / 'Analista de Datos / BI'; NEVER use "
            "'Automation' in a QA headline — use 'QA / Test Analyst (Functional and Data Validation)' / "
            "'Analista QA (Validación Funcional y de Datos)'; language qualifiers like '(Canadian French)' are allowed).\n"
            "Summary rules for this role:\n"
            "- The summary MUST describe the SAME single profile as the headline (e.g. a Support Analyst headline must "
            "open as a Support Analyst, NEVER with 'Software engineer and technical lead'; a QA Analyst headline must "
            "open as a QA / Test Analyst, NEVER with 'Software engineer').\n"
            "- Never attach '13+ years' directly to a title the candidate never held; phrase tenure as '13+ years in "
            "insurance and financial technology' (Spanish: 'más de 13 años en tecnología de seguros y servicios financieros') "
            "and then list the relevant skills.\n"
            "- Never attach '13+ years' to Spring Boot: candidate has 13+ years in insurance and financial technology, "
            "and 5 years with Spring Boot (Aug 2021 – Jul 2026). Stating '5 years with Spring Boot' is allowed.\n"
            "- Never present AWS Cloud Practitioner as held or certified in the summary; omit it from the summary or "
            "include the exact '(course completed, exam pending)' / '(curso completado, examen pendiente)' qualifier.\n"
            "- Do not copy adjectives from the job posting that are not in <facts> (e.g. 'secured', 'scalable', 'cloud-native').\n"
            "- Never write finance/audit claims not in <facts>: 'before the close', 'audit-ready', 'internal controls', "
            "'audit support', 'month-end', 'financial close'.\n"
            "- Use only ONE team-size figure per resume (prefer '12 developers' / '12 desarrolladores' from the code review bullet); "
            "never mix 12 and 15 in the same resume.\n"
            "- In Spanish, always write the UST platform phrase as 'una plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander' "
            "(never leave an empty 'de (' pattern).\n"
            "- For QA roles, NEVER claim writing test plans or test cases; describe only data-integrity validation with SQL, "
            "functional validation, defect/ticket tracking, and UAT support.\n"
            f"ATS keywords of this role: {', '.join(role.ats_keywords)}\n"
            f"Emphasis: {role.focus}\n"
            "Mirror one of these keywords ONLY when the facts support it; the others stay out of the resume. "
            "The summary must be specific to this role and must not read like any other role's summary.\n"
        )
    if role.exclude_jobs:
        text += f"Leave these jobs out of the resume entirely (do not return an entry for them): {', '.join(role.exclude_jobs)}.\n"
    if role.must_include:
        text += ("These master bullets must stay in the resume (keep them, you may reword them to the posting): "
                 + "; ".join(f"job {r.partition(':')[0]} bullet about {r.partition(':')[2]}" for r in role.must_include) + ".\n")
    if base.master_json:
        guide = (f"; write the result in {'French' if lang == 'fr' else 'Spanish'} from the facts, the master is only a guide to emphasis"
                 if lang != "en" else "")
        text += (
            "\nThis candidate's master resume for the role (English), the starting point to adapt to the "
            "posting. Reorder, reword and mirror the posting's keywords; keep what already fits; never "
            f"add anything that is not in <facts>{guide}:\n{base.master_json}\n"
        )
    return text + "</target_role>"


def _clean_generic_headline(headline: str, lang: Language, default_fallback: str) -> str:
    """Universal headline hygiene for any non-Java career profile (Compliance, Finance, Marketing, HR, etc.)."""
    import re

    h = (headline or "").strip()
    if not h:
        return default_fallback

    # 1. Strip gender markers like (H/F), (f/m/d), (m/w/d), H/F
    h = re.sub(
        r"\s*(?:\(\s*(?:h\s*/\s*f|f\s*/\s*h|f\s*/\s*m\s*/\s*d|m\s*/\s*w\s*/\s*d|m\s*/\s*f\s*/\s*d)\s*\)"
        r"|\b(?:h\s*/\s*f|f\s*/\s*h|f\s*/\s*m\s*/\s*d|m\s*/\s*w\s*/\s*d|m\s*/\s*f\s*/\s*d)\b)",
        "",
        h,
        flags=re.IGNORECASE,
    )
    # 2. Strip multi-level seniority codes like Pl, Sr & Spec, Jr/Ssr, Ssr
    h = re.sub(r"\b(?:pl,\s*sr\s*&\s*spec|pl,\s*sr|jr\s*/\s*ssr|ssr|semi[- ]?senior)\b", "", h, flags=re.IGNORECASE)
    # 3. Strip team/department/location suffixes after comma, pipe, or spaced dash
    h = re.split(r"\s*(?:,|\||(?:\s+[-–—]\s+))\s*", h)[0].strip()
    # 4. Move trailing "Senior" / "Sr." to the front (e.g. "Compliance Analyst Senior" -> "Senior Compliance Analyst")
    m_trailing_sr = re.match(r"^(.+?)\s+(?:senior|sr\.?)$", h, flags=re.IGNORECASE)
    if m_trailing_sr:
        base_role = m_trailing_sr.group(1).strip()
        if lang == "en" and not re.match(r"^(?:senior|sr\.?)\b", base_role, flags=re.IGNORECASE):
            h = f"Senior {base_role}"
        else:
            h = f"{base_role} Senior" if lang == "es" else f"{base_role} sénior"
    h = re.sub(r"\s{2,}", " ", h).strip(" -–—,/")

    if not h:
        return default_fallback
    # If an English headline still has untranslated Spanish/French title nouns, use the fallback
    if lang == "en" and re.search(r"\b(?:desarrollador|ingeniero|analista|consultor|especialista|d[ée]veloppeur|ing[ée]nieur|analyste|conseiller)\b", h, re.IGNORECASE):
        return default_fallback
    return h


def normalize_headline(
    headline: str,
    lang: Language,
    master: CVMaster | None = None,
    role_base: RoleBase | None = None,
) -> str:
    """Enforce hard headline guardrails:
    - Never Full-Stack, never Data Engineer, never QA Automation (for Java/software profiles).
    - Never copy seniority codes (Pl, Sr & Spec, Jr/Ssr), gender markers (H/F, f/m/d, m/w/d),
      team/department names after a comma/dash/pipe, or a language different from `lang`.
    - Put 'Senior' before the role, never at the end.
    - Map to a clean truthful headline in `lang` (for non-Java profiles, cleans the title without
      forcing 'Java Developer').
    """
    import re

    if not is_java_profile(master):
        fallback = ""
        if role_base is not None and role_base.role.headline:
            fallback = role_base.role.headline
        elif master is not None:
            try:
                fallback = master.default_title(lang)
            except Exception:
                fallback = master.default_title("en")
        return _clean_generic_headline(headline, lang, fallback or "Professional")

    h = (headline or "").strip()
    if not h:
        return "Desarrollador Java Backend" if lang == "es" else ("Développeur Java" if lang == "fr" else "Java Developer")

    # Preserve clean bilingual support titles with (Canadian French) / (Bilingual)
    if lang == "en" and re.fullmatch(r"(?:Bilingual\s+)?(?:Product\s+|Application\s+|Technical\s+)?Support\s+Analyst(?:\s+\((?:Canadian\s+French|Bilingual)\))?", h, re.IGNORECASE):
        return h

    # 1. Hard role-family overrides first
    if re.search(r"\bfull[- ]?stack\b", h, re.IGNORECASE):
        return "Desarrollador Java Backend" if lang == "es" else ("Développeur Java Backend" if lang == "fr" else "Java Backend Developer")
    if re.search(r"\b(?:data\s+engineer\w*|ingeniero\s+de\s+datos\w*|especialista\s+en\s+datos(?:\s*/\s*bi)?|snowflake|dbtcore)\b", h, re.IGNORECASE):
        return "Analista de Datos / BI" if lang == "es" else ("Analyste de données / BI" if lang == "fr" else "Data / BI Analyst")
    if re.search(r"\b(?:automation|automatizador(?:a|/a)?|automatizaci[óo]n)\b", h, re.IGNORECASE):
        return (
            "Analista QA (Validación Funcional y de Datos)"
            if lang == "es"
            else ("Analyste QA" if lang == "fr" else "QA / Test Analyst (Functional and Data Validation)")
        )

    low = h.lower()
    has_multi_level_code = bool(re.search(r"\b(?:pl,?\s*sr|jr\s*/\s*ssr|ssr|semi[- ]?senior|mid[- ]?level|intermediate|ii\b)\b", low))
    has_senior = bool(re.search(r"\b(?:senior|sr\.?|confirm[ée])\b", low)) and not has_multi_level_code

    if lang == "es":
        if re.search(r"\b(?:datos|data|bi\b|power\s*bi|etl|analytics|anal[íi]tica)\b", low):
            return "Analista de Datos / BI"
        if re.search(r"\b(?:qa|calidad|test(?:ing)?|pruebas)\b", low):
            return "Analista QA (Validación Funcional y de Datos)"
        if re.search(r"\b(?:soporte|support|producci[óo]n|production)\b", low):
            return "Analista de Soporte de Aplicaciones"
        if re.search(r"\b(?:funcional|functional)\b", low):
            return "Analista Funcional"
        if re.search(r"\b(?:sistemas|systems|business\s+analyst|analista\s+de\s+negocio|agile\s+business\s+analyst|analyst|analista)\b", low):
            return "Analista de Sistemas"
        if re.search(r"\b(?:implementaci[óo]n|implementation|consultor|consultant)\b", low):
            return "Consultor de Implementación"
        if re.search(r"\b(?:oracle|pl/sql)\b", low):
            return "Desarrollador Oracle PL/SQL"
        if re.search(r"\b(?:back[- ]?end|back\b|microservicios|microservices|spring\s*boot)\b", low):
            return "Desarrollador Java Backend"
        return "Desarrollador Java"

    if lang == "fr":
        if re.search(r"\b(?:donn[ée]es|data|bi\b|power\s*bi)\b", low):
            return "Analyste de données / BI"
        if re.search(r"\b(?:qa|qualit[ée]|test)\b", low):
            return "Analyste QA"
        if re.search(r"\b(?:fonctionnel|functional)\b", low):
            return "Analyste fonctionnel"
        if re.search(r"\b(?:affaires|business\s+analyst|analyste)\b", low):
            return "Analyste d'affaires"
        if re.search(r"\b(?:back[- ]?end|microservices|spring\s*boot)\b", low):
            return "Développeur Java Backend"
        return "Développeur Java sénior" if has_senior else "Développeur Java"

    # English (lang == 'en')
    sr = "Senior " if has_senior else ""
    if re.search(r"\bpower\s*bi\b", low):
        return f"{sr}Power BI Developer"
    if re.search(r"\b(?:data\s*/\s*bi|bi\s+analyst|business\s+intelligence|data\s+analyst|datos)\b", low):
        return f"{sr}Data / BI Analyst" if "bi" in low else f"{sr}Data Analyst"
    if re.search(r"\b(?:qa|quality\s+assurance|test\s+analyst|test\s+engineer|product\s+testing)\b", low):
        return f"{sr}QA Engineer" if "qa engineer" in low else "QA / Test Analyst (Functional and Data Validation)"
    if re.search(r"\b(?:production\s+support|production\s+application\s+support)\b", low):
        return f"{sr}Production Support Analyst"
    if re.search(r"\b(?:application\s+support|business\s+application\s+support|support\s+analyst|support\s+engineer|soporte)\b", low):
        return f"{sr}Application Support Analyst"
    if re.search(r"\btechnical\s+business\s+analyst\b", low):
        return f"{sr}Technical Business Analyst"
    if re.search(r"\b(?:business\s+systems\s+analyst|systems\s+analyst|process\s+enablement\s+analyst|sistemas)\b", low):
        return f"{sr}Business Systems Analyst"
    if re.search(r"\b(?:business\s+analyst|functional\s+analyst|analista)\b", low):
        return f"{sr}Business Analyst"
    if re.search(r"\b(?:implementation\s+(?:consultant|specialist)|solutions?\s+consultant|professional\s+services\s+consultant)\b", low):
        return f"{sr}Implementation Consultant"
    if re.search(r"\b(?:oracle|pl/sql)\b", low):
        return f"{sr}Oracle PL/SQL Developer"
    if re.search(r"\b(?:back[- ]?end|spring\s*boot|microservices|microservicios)\b", low):
        return f"{sr}Java Backend Developer"
    if re.search(r"\bsoftware\s+engineer\b", low) and "java" not in low:
        return f"{sr}Software Engineer"
    if re.search(r"\bapplication\s+developer\b", low) and "java" not in low:
        return f"{sr}Application Developer"
    return f"{sr}Java Developer"


class ResumeWriterAgent:
    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = structured_llm(llm, ResumeContent)

    def write(
        self,
        jd_text: str,
        master: CVMaster,
        lang: Language,
        candidate_notes: str = "",
        previous: ResumeContent | None = None,
        feedback: list[str] | None = None,
        quebec: bool = False,
        role_base: RoleBase | None = None,
    ) -> ResumeContent:
        result = self._llm.invoke(
            build_messages(jd_text, master, lang, candidate_notes, previous, feedback, quebec, role_base)
        )
        assert isinstance(result, ResumeContent)
        result.title = normalize_headline(result.title, lang, master=master, role_base=role_base)
        return result

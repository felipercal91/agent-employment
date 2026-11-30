"""What the writer agent produces: only the tailorable parts of the CV."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from job_assistant.cv.master import CVMaster
from job_assistant.tailoring.market import Language


class Bullet(BaseModel):
    lead: str = Field(description="Opening phrase shown in bold, 3-8 words, starts with a past-tense verb")
    rest: str = Field(description="The rest of the bullet, continuing the sentence")

    def text(self) -> str:
        return f"{self.lead} {self.rest}".strip()


class JobBullets(BaseModel):
    job_id: str = Field(description="Id of the job from the facts (e.g. 'ust')")
    bullets: list[Bullet]


class PlanItem(BaseModel):
    requirement: str = Field(description="One of the posting's most important requirements")
    evidence: str = Field(description="The fact (short quote) that supports it, or 'none' if the facts do not")
    placement: str = Field(description="Where it will appear: summary, a job's bullet, competencies or nowhere")


class ResumeContent(BaseModel):
    # Written first, so the writer decides what the posting needs before writing anything else.
    tailoring_plan: list[PlanItem] = Field(
        default_factory=list, description="The 5-8 key requirements of the posting mapped to the facts"
    )
    title: str = Field(description="Headline under the name, e.g. 'Senior Java Developer'")
    summary: str = Field(description="Professional summary, about 3 lines: 3 sentences, at most 60 words")
    competencies: list[str] = Field(description="8-12 core competencies, most relevant first")
    experience: list[JobBullets] = Field(description="One entry per job id, in the facts' order")
    tools: list[str] = Field(description="Tools & Technology, chosen ONLY from the facts' list, most relevant first")
    methodologies: list[str] = Field(description="Methodologies, chosen ONLY from the facts' list")

    def all_text(self) -> str:
        parts = [self.title, self.summary, *self.competencies]
        for job in self.experience:
            parts.extend(b.text() for b in job.bullets)
        return "\n".join(parts)


# An em dash, or a spaced en dash / hyphen unless it sits between two digits (a range like 2021 – 2026).
_DASH_PUNCTUATION = re.compile(r"\s*—\s*|(?<=\D)\s+[–-]\s+|\s+[–-]\s+(?=\D)")
_REPEATED_PHRASE_RE = re.compile(
    r"\b([A-Za-zÀ-ÿ0-9]+(?:[ \t]+[A-Za-zÀ-ÿ0-9]+){1,5})[ \t]+\1\b",
    re.IGNORECASE,
)
_UST_SPANISH_PLATFORM_RE = re.compile(
    r"\b(una\s+)?plataforma\s+(?:core\s+)?de\s+(?:seguros\s+)?\(iAxis/INSIS\)\s+de\s+USD\s+6\s*M(?:\s+para\s+Zurich\s+Santander)?",
    re.IGNORECASE,
)
_SISTEMAS_DE_HEREDADOS_RE = re.compile(r"\bsistemas\s+de\s+heredados\b", re.IGNORECASE)
_SPRING_BOOT_VERSIONS_RE = re.compile(
    r"\b(Spring\s+Boot)\s*\((?:latest\s+versions?|últimas\s+versiones|ultimas\s+versiones|dernières\s+versions?)\)",
    re.IGNORECASE,
)


def fix_broken_spanish_phrases(text: str) -> str:
    """Repair Spanish UST iAxis/INSIS phrase, 'sistemas de heredados', Spanish 'validation', and strip Spring Boot '(latest versions)'."""
    def _repl(m: re.Match[str]) -> str:
        prefix = "una " if m.group(1) else ""
        return f"{prefix}plataforma core de seguros (iAxis/INSIS) de USD 6 M para Zurich Santander"

    out = _UST_SPANISH_PLATFORM_RE.sub(_repl, text)
    out = _SISTEMAS_DE_HEREDADOS_RE.sub("sistemas de seguros heredados", out)
    out = _SPRING_BOOT_VERSIONS_RE.sub(r"\1", out)
    # Translate Spanish-context 'validation' and 'Reporting' when surrounded by Spanish prepositions/conjunctions
    out = re.sub(r"\b(y|de|e|o|la|con)\s+validation\b", r"\1 validación", out, flags=re.IGNORECASE)
    out = re.sub(r"\bvalidation\s+(en|de|para|con|y)\b", r"validación \1", out, flags=re.IGNORECASE)
    out = re.sub(r"\bReporting\s+y\s+análisis\b", "Reportería y análisis", out)
    out = re.sub(r"\breporting\s+y\s+análisis\b", "reportería y análisis", out, flags=re.IGNORECASE)
    return out


def translate_spanish_english_leaks(text: str) -> str:
    """Replace common untranslated English words ('validation', 'reporting') inside a Spanish ('es') resume."""
    out = re.sub(r"\bValidation\b", "Validación", text)
    out = re.sub(r"\bvalidation\b", "validación", out, flags=re.IGNORECASE)
    out = re.sub(r"\bReporting\b", "Reportería", out)
    out = re.sub(r"\breporting\b", "reportería", out, flags=re.IGNORECASE)
    return out


def deduplicate_repeated_phrases(text: str) -> str:
    """Collapse consecutive repeated 2-to-6-word phrases (e.g. 'y servicios financieros y servicios financieros')."""
    prev = None
    out = text
    while out != prev:
        prev = out
        out = _REPEATED_PHRASE_RE.sub(r"\1", out)
    return out


def strip_dashes(text: str) -> str:
    """Dashes used as punctuation become commas. Ranges such as 2021-2026 and words like "cloud-native" stay."""
    return deduplicate_repeated_phrases(fix_broken_spanish_phrases(_DASH_PUNCTUATION.sub(", ", text)))


def _strip_secondary_team_numbers(b: Bullet) -> Bullet:
    """Remove secondary team-size figures (15 or 10) from a bullet when 12 is the canonical team size."""
    lead, rest = b.lead, b.rest
    # Handle split across lead and rest (e.g. lead='Trabajé con un equipo de 10', rest='desarrolladores y analistas en...')
    if re.search(r"\ba\s+un\s+equipo\s+de\s+(?:15|10)\s*$", lead, re.I) and re.match(r"^\s*desarrolladores\s+y\s+analistas\b", rest, re.I):
        lead = re.sub(r"\ba\s+un\s+equipo\s+de\s+(?:15|10)\s*$", "a desarrolladores y analistas", lead, flags=re.I)
        rest = re.sub(r"^\s*desarrolladores\s+y\s+analistas\s*", "", rest, flags=re.I)
    elif re.search(r"\bcon\s+un\s+equipo\s+de\s+(?:15|10)\s*$", lead, re.I) and re.match(r"^\s*desarrolladores\s+y\s+analistas\b", rest, re.I):
        lead = re.sub(r"\bcon\s+un\s+equipo\s+de\s+(?:15|10)\s*$", "con desarrolladores y analistas", lead, flags=re.I)
        rest = re.sub(r"^\s*desarrolladores\s+y\s+analistas\s*", "", rest, flags=re.I)
    elif re.search(r"\ba\s+team\s+of\s+(?:15|10)\s*$", lead, re.I) and re.match(r"^\s*developers\s+and\s+analysts\b", rest, re.I):
        lead = re.sub(r"\ba\s+team\s+of\s+(?:15|10)\s*$", "developers and analysts", lead, flags=re.I)
        rest = re.sub(r"^\s*developers\s+and\s+analysts\s*", "", rest, flags=re.I)

    def _clean_part(s: str) -> str:
        s = re.sub(r"\ba\s+team\s+of\s+(?:15|10)\s+developers(?:\s+and\s+analysts)?\b", "developers and analysts", s, flags=re.I)
        s = re.sub(r"\b(?:15|10)\s+developers(?:\s+and\s+analysts)?\b", "developers and analysts", s, flags=re.I)
        s = re.sub(r"\bun\s+equipo\s+de\s+(?:15|10)\s+desarrolladores(?:\s+y\s+analistas)?\b", "desarrolladores y analistas", s, flags=re.I)
        s = re.sub(r"\b(?:15|10)\s+desarrolladores(?:\s+y\s+analistas)?\b", "desarrolladores y analistas", s, flags=re.I)
        s = re.sub(r"\bune\s+équipe\s+de\s+(?:15|10)\s+développeurs(?:\s+et\s+analystes)?\b", "des développeurs et analystes", s, flags=re.I)
        s = re.sub(r"\b(?:15|10)\s+développeurs(?:\s+et\s+analystes)?\b", "développeurs et analystes", s, flags=re.I)
        return s

    return Bullet(lead=_clean_part(lead), rest=_clean_part(rest))


def normalize_team_size(content: ResumeContent) -> ResumeContent:
    """Ensure only one team-size figure is used per resume (prefer '12 developers' / '12 desarrolladores'; never mix 12 and 15)."""
    if not any(j.job_id == "ust" for j in content.experience):
        return content

    summary = re.sub(
        r"\b10\s*(?:[-–]|to|a|à)\s*15\s+(developers|desarrolladores|développeurs)\b",
        r"12 \1",
        content.summary,
        flags=re.I,
    )
    summary = re.sub(
        r"\b15\s+(developers(?:\s+and\s+analysts)?|desarrolladores(?:\s+y\s+analistas)?|développeurs(?:\s+et\s+analystes)?)\b",
        lambda m: "12 developers" if "dev" in m.group(1).lower() else ("12 desarrolladores" if "des" in m.group(1).lower() else "12 développeurs"),
        summary,
        flags=re.I,
    )

    ust_job = next(j for j in content.experience if j.job_id == "ust")
    ust_text = " ".join(b.text() for b in ust_job.bullets)
    has_12 = bool(re.search(r"\b12\s+(?:distributed\s+)?(?:developers|desarrolladores|développeurs)\b", ust_text, re.I))

    new_experience: list[JobBullets] = []
    promoted_to_12 = has_12
    for job in content.experience:
        new_bullets: list[Bullet] = []
        for b in job.bullets:
            if job.job_id == "ust" and not promoted_to_12 and re.search(r"\b15\b", b.text()):
                # Promote this UST team-size mention from 15 to 12
                lead, rest = b.lead, b.rest
                if re.search(r"\bun\s+equipo\s+de\s+15\s*$", lead, re.I) and re.match(r"^\s*desarrolladores(?:\s+y\s+analistas)?\b", rest, re.I):
                    lead = re.sub(r"\bun\s+equipo\s+de\s+15\s*$", "un equipo distribuido de 12 desarrolladores", lead, flags=re.I)
                    rest = re.sub(r"^\s*desarrolladores(?:\s+y\s+analistas)?\s*", "", rest, flags=re.I)
                else:
                    lead = re.sub(r"\b(?:a\s+team\s+of\s+)?15\s+developers(?:\s+and\s+analysts)?\b", "a distributed team of 12 developers", lead, flags=re.I)
                    rest = re.sub(r"\b(?:a\s+team\s+of\s+)?15\s+developers(?:\s+and\s+analysts)?\b", "a distributed team of 12 developers", rest, flags=re.I)
                    lead = re.sub(r"\b(?:un\s+equipo\s+de\s+)?15\s+desarrolladores(?:\s+y\s+analistas)?\b", "un equipo distribuido de 12 desarrolladores", lead, flags=re.I)
                    rest = re.sub(r"\b(?:un\s+equipo\s+de\s+)?15\s+desarrolladores(?:\s+y\s+analistas)?\b", "un equipo distribuido de 12 desarrolladores", rest, flags=re.I)
                new_bullets.append(Bullet(lead=lead, rest=rest))
                promoted_to_12 = True
            else:
                new_bullets.append(_strip_secondary_team_numbers(b))
        new_experience.append(job.model_copy(update={"bullets": new_bullets}))

    return content.model_copy(update={"summary": summary, "experience": new_experience})


def _clause_key(s: str) -> str:
    words = re.findall(r"[\wÀ-ÿ]+", s.lower())
    return " ".join(words) if len(words) >= 6 else ""


def deduplicate_repeated_clauses(content: ResumeContent) -> ResumeContent:
    """Remove any 6+-word sentence or comma-separated clause repeated in a later bullet within the same resume."""
    seen: set[str] = set()
    for raw_clause in re.split(r"[.;,\n]+", content.summary):
        key = _clause_key(raw_clause)
        if key:
            seen.add(key)

    new_experience: list[JobBullets] = []
    for job in content.experience:
        new_bullets: list[Bullet] = []
        for b in job.bullets:
            full_text = b.text()
            full_clauses = [c.strip() for c in re.split(r"[.;,\n]+", full_text) if c.strip()]
            clause_keys = [_clause_key(c) for c in full_clauses]
            # Check if any trailing comma-separated clause in b.rest is already in seen
            rest = b.rest
            rest_parts = [p for p in re.split(r"(,\s*)", rest)]
            if len(rest_parts) >= 3:
                kept_segments: list[str] = []
                i = 0
                while i < len(rest_parts):
                    seg = rest_parts[i]
                    k = _clause_key(seg)
                    if k and k in seen and kept_segments:
                        # Drop the preceding comma separator and this repeated trailing clause
                        if kept_segments and re.fullmatch(r",\s*", kept_segments[-1]):
                            kept_segments.pop()
                            if seg.rstrip().endswith("."):
                                kept_segments[-1] = kept_segments[-1].rstrip(".") + "."
                        i += 2
                        continue
                    kept_segments.append(seg)
                    i += 1
                rest = "".join(kept_segments).strip()

            updated = Bullet(lead=b.lead, rest=rest)
            for raw_clause in re.split(r"[.;,\n]+", updated.text()):
                key = _clause_key(raw_clause)
                if key:
                    seen.add(key)
            new_bullets.append(updated)
        new_experience.append(job.model_copy(update={"bullets": new_bullets}))
    return content.model_copy(update={"experience": new_experience})


def fix_spring_boot_tenure(summary: str) -> str:
    """Ensure English/Spanish/French summaries never attach '13+ years' directly to Spring Boot without stating '5 years'."""
    if not re.search(r"\b13\+?\s*(?:years|yrs|años|ans)\b", summary, re.I) or not re.search(r"\bSpring\s+Boot\b", summary, re.I):
        return summary
    if re.search(r"\b5\+?\s*(?:years|yrs|años|ans)\b[^.]{0,50}\bSpring\s+Boot\b", summary, re.I) or re.search(
        r"\bSpring\s+Boot\b[^.]{0,30}\b5\+?\s*(?:years|yrs|años|ans)\b", summary, re.I
    ):
        return summary
    out = re.sub(
        r"\bbuilding\s+Java\s+8/17\s+and\s+Spring\s+Boot\s+microservices\b",
        "building Java 8/17 systems and 5 years with Spring Boot microservices",
        summary,
        flags=re.I,
    )
    if out != summary:
        return out
    out = re.sub(
        r"\b(13\+?\s*(?:years|yrs)\b[^.]{0,140}?)(?:,\s*|\s+(?:and|with|in|building|developing)\s+)Spring\s+Boot\b",
        r"\1, and 5 years with Spring Boot",
        summary,
        count=1,
        flags=re.I,
    )
    if out != summary:
        return out
    out = re.sub(
        r"\b(13\+?\s*años\b[^.]{0,120}?)\b(?:y|con|en)\s+Spring\s+Boot\b",
        r"\1y 5 años con Spring Boot",
        summary,
        count=1,
        flags=re.I,
    )
    return out


def without_dash_punctuation(content: ResumeContent) -> ResumeContent:
    cleaned = content.model_copy(update={
        "title": strip_dashes(content.title),
        "summary": fix_spring_boot_tenure(strip_dashes(content.summary)),
        "competencies": [strip_dashes(c) for c in content.competencies],
        "experience": [
            job.model_copy(update={"bullets": [
                Bullet(lead=strip_dashes(b.lead), rest=strip_dashes(b.rest)) for b in job.bullets
            ]})
            for job in content.experience
        ],
    })
    return deduplicate_repeated_clauses(normalize_team_size(cleaned))


def normalize(content: ResumeContent, master: CVMaster, lang: Language) -> tuple[ResumeContent, list[str]]:
    """Enforce structure the facts dictate; return the content and what had to be fixed."""
    problems: list[str] = []
    by_id = {j.job_id: j for j in content.experience}
    ordered: list[JobBullets] = []
    for job_id in master.job_ids():
        if job_id in by_id and by_id[job_id].bullets:
            ordered.append(by_id[job_id])
        else:
            problems.append(f"Job '{job_id}' had no bullets; the original bullets were used.")
            original = next(j for j in master.jobs(lang) if j.id == job_id)
            ordered.append(JobBullets(job_id=job_id, bullets=[Bullet(lead="", rest=b) for b in original.bullets]))
    unknown_jobs = set(by_id) - set(master.job_ids())
    if unknown_jobs:
        problems.append(f"Unknown job ids dropped: {', '.join(sorted(unknown_jobs))}")

    def subset(items: list[str], allowed: list[str], label: str) -> list[str]:
        allowed_map = {a.casefold(): a for a in allowed}
        kept, dropped = [], []
        for item in items:
            match = allowed_map.get(item.strip().casefold())
            if match and match not in kept:
                kept.append(match)
            elif not match:
                dropped.append(item)
        if dropped:
            problems.append(f"{label}: not in your facts, removed: {', '.join(dropped)}")
        return kept or list(allowed)

    tools = master.tools(lang) if master.keep_all_tools() else subset(content.tools, master.tools(lang), "Tools")
    methods = subset(content.methodologies, master.methodologies(lang), "Methodologies")
    fixed = content.model_copy(update={"experience": ordered, "tools": tools, "methodologies": methods})
    if lang == "es":
        fixed = fixed.model_copy(update={
            "title": translate_spanish_english_leaks(fixed.title),
            "summary": translate_spanish_english_leaks(fixed.summary),
            "competencies": [translate_spanish_english_leaks(c) for c in fixed.competencies],
            "experience": [
                j.model_copy(update={"bullets": [
                    Bullet(lead=translate_spanish_english_leaks(b.lead), rest=translate_spanish_english_leaks(b.rest))
                    for b in j.bullets
                ]})
                for j in fixed.experience
            ],
        })
    return without_dash_punctuation(fixed), problems

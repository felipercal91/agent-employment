"""Independent pass over generated resumes: do they clear the hard filters?

It re-runs the deterministic checks (no LLM) on the saved result of every resume, plus the rules that
only make sense on the finished PDF. A resume FAILS on any blocker, needs REVIEW on a major issue,
and PASSES otherwise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from job_assistant.cv.checks import MAX_PAGES, Finding, run_checks, skills_only_claims
from job_assistant.cv.content import ResumeContent
from job_assistant.cv.master import CVMaster
from job_assistant.cv.roles import Role, match_role, ungrounded_terms
from job_assistant.tailoring.market import Language, detect_market

# A language level, not a technology: "React Native" and "cloud-native" are fine, "Spanish (native)" is not.
LEVEL_WORDS = re.compile(
    r"\b(C1|C2|B1|B2|fluent|fluency|proficient|proficiency)\b|\bnative\s+(?:speaker|level|proficiency)\b"
    r"|\((?:native|fluent)\)|\bmother tongue\b|\blangue maternelle\b",
    re.IGNORECASE,
)
DASH_PUNCTUATION = re.compile(r"—|(?<=\D)\s+[–-]\s+|\s+[–-]\s+(?=\D)")
PASS, REVIEW, FAIL = "PASA", "REVISAR", "FALLA"


@dataclass
class Verdict:
    name: str
    status: str
    issues: list[Finding] = field(default_factory=list)
    role: str = ""


def pdf_text(pdf: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf)).pages)


def page_count(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(str(pdf)).pages)


def verify_resume(
    name: str, content: ResumeContent, lang: Language, jd_text: str, pages: int, text_of_pdf: str,
    master: CVMaster, roles: list[Role] | None = None, title: str = "", location: str = "", company: str = "",
) -> Verdict:
    source = master.source_text(lang)
    quebec = detect_market(jd_text, location, company).is_quebec
    # The skills-only claim is re-reported below as a blocker; drop the softer copy from run_checks.
    issues = [f for f in run_checks(content, lang, source, jd_text, pages, quebec, master)
              if not f.problem.startswith("Tools claimed in a bullet")]
    if pages > MAX_PAGES:
        issues.append(Finding("blocker", f"The PDF has {pages} pages (maximum {MAX_PAGES}).", "Cut weaker bullets."))
    claimed = skills_only_claims(content, master, lang)
    if claimed:
        issues.append(Finding("blocker", f"Tools claimed on a job whose facts do not mention them: {', '.join(claimed)}",
                              "Keep them in the Tools line only."))
    role_name = ""
    if roles:
        picked = match_role(title, jd_text, roles).role
        role_name = picked.name
        for term in ungrounded_terms(picked, content.all_text() + " " + " ".join(content.tools), source):
            issues.append(Finding("blocker", f"Claims '{term}' (role {picked.name}) without support in the facts.",
                                  "Remove it."))
    if DASH_PUNCTUATION.search(content.all_text()):
        issues.append(Finding("major", "Dashes used as punctuation in the summary, competencies or bullets.", "Use commas."))
    if LEVEL_WORDS.search(text_of_pdf):
        issues.append(Finding("blocker", "A language level or proficiency word appears in the PDF.", "List languages by name only."))
    shown_jobs = {j.id: j for j in master.jobs(lang)}
    expected_stacks = sum(1 for e in content.experience if shown_jobs.get(e.job_id) and shown_jobs[e.job_id].stack)
    printed_stacks = len(re.findall(r"Stack(?: technique| técnico)?\s*:", text_of_pdf))
    if printed_stacks != expected_stacks:
        issues.append(Finding("blocker", f"{printed_stacks} Stack lines in the PDF for {expected_stacks} jobs.",
                              "Every job shown prints its Stack line."))
    if not master.contact_for(lang).get("phone") and re.search(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}", text_of_pdf):
        issues.append(Finding("blocker", "A phone number appears in the PDF.", "The contact line has no phone."))
    pmp = re.search(r"PMP[^•\n]*", " ".join(text_of_pdf.split()))
    if pmp and lang == "en" and "PMP: in progress (application approved, exam pending)" not in " ".join(text_of_pdf.split()):
        issues.append(Finding("blocker", "PMP is not written as 'in progress (application approved, exam pending)'.",
                              "Use the certification line from cv_master.toml as is."))
    has_authorization = re.search(r"permanent resident|r[ée]sident permanent", text_of_pdf, re.IGNORECASE)
    if lang == "es":  # the Chile resume carries neither the Canadian work authorization nor a mailing address
        header = text_of_pdf.split("RESUMEN PROFESIONAL")[0]
        address = master.contact.get("location", "")
        if has_authorization:
            issues.append(Finding("blocker", "The Chile resume shows the Canadian work authorization.", "Remove that line."))
        if address and address in header:
            issues.append(Finding("blocker", "The Chile resume shows the mailing address in its header.", "Chile has no address."))
    elif not has_authorization:
        issues.append(Finding("major", "No work authorization line in the PDF.", "Add the work authorization line."))
    for field_name in ("email", "phone"):
        value = master.contact_for(lang).get(field_name, "")
        if value and value not in text_of_pdf:
            issues.append(Finding("major", f"The contact {field_name} is missing from the PDF.", "Check the header."))
    status = FAIL if any(i.severity == "blocker" for i in issues) else REVIEW if any(
        i.severity == "major" for i in issues) else PASS
    return Verdict(name, status, issues, role_name)


def _field(header: str, key: str) -> str:
    m = re.search(rf"^{key}:\s*(.*)$", header, re.MULTILINE)
    return m.group(1).strip() if m else ""


def verify_folder(
    folder: Path,
    master: CVMaster,
    roles: list[Role] | None = None,
    require_hr_review: bool = False,
) -> Verdict | None:
    """Verify one posting folder (PDF + resume_content.json + job_description.txt + revision_hr.md);
    None if it has no resume. Dry runs without revision_hr.md never pass as verified."""
    from job_assistant.cv.checks import near_duplicate_check, tailored_body

    pdfs = sorted(folder.glob("*.pdf"))
    content_file, jd_file = folder / "resume_content.json", folder / "job_description.txt"
    review_md, review_json = folder / "revision_hr.md", folder / "hr_review.json"
    if not (pdfs and content_file.is_file() and jd_file.is_file()):
        return None
    pdf = pdfs[0]
    content = ResumeContent.model_validate(json.loads(content_file.read_text(encoding="utf-8")))
    jd_text = jd_file.read_text(encoding="utf-8").split("\n\n", 1)[-1]
    lang: Language = "es" if "_CV_ES_" in pdf.name else "fr" if "_CV_" in pdf.name else "en"
    verdict = verify_resume(
        folder.name, content, lang, jd_text, page_count(pdf), pdf_text(pdf), master, roles,
        title=_field(jd_text, "Title"), location=_field(jd_text, "Location"), company=_field(jd_text, "Company"),
    )
    # 1. Dry runs without revision_hr.md must never produce 'verified' (PASS) CVs
    is_dry_folder = "dry" in str(folder).lower()
    if (require_hr_review or is_dry_folder) and (not review_md.is_file() or review_md.stat().st_size == 0):
        verdict.issues.append(
            Finding(
                "blocker",
                "Missing revision_hr.md from HR fiscalizador (dry runs cannot produce verified CVs).",
                "Always run the HR fiscalizador via postular and write revision_hr.md.",
            )
        )
    elif review_json.is_file():
        try:
            hr_data = json.loads(review_json.read_text(encoding="utf-8"))
            scores = hr_data.get("scores") or {}
            vals = [
                float(scores[k])
                for k in ("requirements_coverage", "truthfulness", "human_tone", "clarity", "ats_keywords")
                if k in scores
            ]
            if vals:
                avg = round(sum(vals) / len(vals), 1)
                if avg < 7.0:
                    verdict.issues.append(
                        Finding(
                            "major",
                            f"HR fiscalizador score is {avg}/10 (below 7.0 required for 'CV listo – revisar').",
                            "Keep status as 'Revisar' until HR score >= 7.0.",
                        )
                    )
        except Exception:
            pass

    # 2. Near-duplicate check (>= 88%) against same-day sibling CVs (comparing body, not headline)
    day_root = folder.parent.parent if folder.parent.name == "Chile" else folder.parent
    sibling_texts: list[tuple[str, str]] = []
    if day_root.is_dir():
        for sib_file in sorted(day_root.rglob("resume_content.json")):
            if sib_file.parent == folder:
                continue
            try:
                sib_c = ResumeContent.model_validate_json(sib_file.read_text(encoding="utf-8"))
                sibling_texts.append((sib_file.parent.name, tailored_body(sib_c)))
            except Exception:
                continue
    for dup_msg in near_duplicate_check(content, sibling_texts=sibling_texts):
        verdict.issues.append(Finding("blocker", dup_msg, "Tailor the CV body specifically to this posting."))

    verdict.status = (
        FAIL
        if any(i.severity == "blocker" for i in verdict.issues)
        else REVIEW
        if any(i.severity == "major" for i in verdict.issues)
        else PASS
    )
    return verdict


def render_verification(verdicts: list[Verdict]) -> str:
    counts = {s: sum(1 for v in verdicts if v.status == s) for s in (PASS, REVIEW, FAIL)}
    lines = [
        "# Verificación de resumes", "",
        f"**{counts[PASS]} pasan · {counts[REVIEW]} para revisar · {counts[FAIL]} fallan** (de {len(verdicts)})", "",
        "| Resultado | Resume | Master | Problemas |", "| --- | --- | --- | --- |",
    ]
    for v in sorted(verdicts, key=lambda v: (v.status != FAIL, v.status != REVIEW, v.name)):
        problems = "; ".join(f"[{i.severity}] {i.problem}" for i in v.issues if i.severity != "minor") or "-"
        lines.append(f"| {v.status} | {v.name} | {v.role or '-'} | {problems.replace('|', '/')} |")
    return "\n".join(lines) + "\n"

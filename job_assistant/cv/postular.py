"""The "Postular" sheet: postings the user chose; the assistant writes a CV for each one.

Rows with Estado empty / "Nuevo" / "Regenerar" / "Forzar" are processed. "Forzar" skips the
requirements-check stop. Results are written back to the same row.
"""

from __future__ import annotations

import logging
import threading
from copy import copy
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from job_assistant.agents.hr_reviewer import HRReviewerAgent
from job_assistant.agents.requirements_agent import RequirementsAgent
from job_assistant.agents.resume_writer import ResumeWriterAgent
from job_assistant.cv.jd import JobDescription, JobDescriptionError, fetch_job_description
from job_assistant.cv.master import CVMaster
from job_assistant.cv.pipeline import DEFAULT_MAX_ROUNDS, Renderer, generate_resume, render_review_report
from job_assistant.cv.masters import load_master_content
from job_assistant.cv.render import render_pdf
from job_assistant.cv.roles import Role, RoleBase, match_role
from job_assistant.profile.candidate import CandidateProfile
from job_assistant.profile.store import ProfileStore
from job_assistant.tailoring.drafts import slugify
from job_assistant.tailoring.chile import check_fully_remote, extract_details, is_chile, spanish_roles
from job_assistant.tailoring.market import Language, detect_market, is_french_text, is_spanish_text
from job_assistant.tracker.workbook import (
    SheetTable,
    TableColumn,
    backup,
    ensure_writable,
    get_workbook_lock,
    write_header,
)

logger = logging.getLogger(__name__)

SHEET = "Postular"

STATUS_READY = "CV listo – revisar"
STATUS_MANUAL = "CV con observaciones"
STATUS_REVIEW = "Revisar"
STATUS_NO_JD = "Falta descripción"
STATUS_MISMATCH = "No cumple requisito"
STATUS_ERROR = "Error"
STATUS_TODO = {"", "nuevo", "regenerar", "forzar"}
STATUS_DISCARDED = "Descartado"
CHILE_FOLDER = "Chile"  # Chilean resumes go in <day folder>/Chile/<Company>_<Role>/
SPANISH_FALLBACK_NOTE = "No hay versión de tu CV en español (cv_master_es.toml): se generó en inglés."
LANGUAGE_FALLBACK_NOTE = "La vacante pide francés pero no hay versión de tu CV en francés: se generó en inglés."
MIN_FULL_DESCRIPTION = 200  # chars: a real job description
MIN_SUMMARY = 40  # chars: a pasted summary, used only when the link cannot be read
SUMMARY_WARNING = "Basado en un resumen corto (el link no se pudo leer): pega la descripción completa para un CV más preciso."
STATUSES = ["Nuevo", "Regenerar", "Forzar", STATUS_REVIEW, STATUS_READY, STATUS_MANUAL, STATUS_NO_JD,
            STATUS_MISMATCH, STATUS_ERROR, "Aplicado", "Descartado"]


def _col(field: str, header: str, width: int, *aliases: str) -> TableColumn:
    return TableColumn(field, header, width, frozenset(aliases))


COLUMNS = [
    _col("link", "Link", 45, "url", "enlace"),
    _col("company", "Empresa", 20, "company"),
    _col("role", "Puesto", 28, "role", "position"),
    _col("location", "Ubicación", 16, "location"),
    _col("language", "Idioma (auto/en/fr)", 10, "idioma", "language"),
    _col("notes", "Notas para el CV", 30, "notas", "notes"),
    _col("description", "Descripción (si el link falla)", 30, "descripcion", "description"),
    _col("status", "Estado", 20, "status"),
    _col("cv_file", "Archivo CV", 40, "cv", "archivo"),
    _col("hr_score", "Puntaje HR", 10, "puntaje", "score"),
    _col("hr_notes", "Observaciones HR", 60, "observaciones"),
    _col("processed", "Procesado", 12, "fecha"),
    # Added for the daily flow: where a posting came from, when it was published, and the gate the
    # assisted-application step will look at (nothing is applied to unless this says Sí).
    _col("fit", "Fit %", 8, "fit", "fit %", "match"),
    _col("approved", "Aprobado (Sí/No)", 14, "aprobado", "approved"),
    _col("source", "Fuente", 14, "fuente", "source"),
    _col("posted", "Publicada", 12, "publicada", "posted"),
    _col("master_role", "Master usado", 40, "master", "master usado"),
    # Chile market (added at the end: no existing column moves). An empty Country means Canada.
    _col("country", "País", 10, "pais", "country"),
    _col("requires_residence", "Requiere residir en Chile", 16, "residencia", "requiere residir en chile"),
    _col("contract", "Tipo de contrato", 16, "contrato", "tipo de contrato"),
    _col("salary_clp", "Sueldo (CLP)", 22, "sueldo", "sueldo clp", "salario"),
    _col("salary", "Salary", 24, "salary", "salary range", "posted salary"),
    # Remote Global track (added at the end: no existing column moves).
    _col("region_allowed", "Country/Region allowed", 24, "region", "country/region allowed"),
    _col("employment_type", "Employment type (employee/contractor/EOR)", 24, "employment type", "employment_type"),
    _col("currency", "Currency", 10, "currency", "moneda"),
    _col("market", "Market", 16, "market", "mercado"),
]
COUNTRY_OPTIONS = ["Canadá", "Chile", "Remoto Global"]
MARKET_OPTIONS = ["Canada", "Chile remote", "USA remote", "LATAM", "Global"]


CHILE_SHEET = "Postular Chile"  # the separate sheet where Grok lists Chilean postings (same columns, Country = Chile)
REMOTE_SHEET = "Postular Remoto"  # Remote Global track (Canada-eligible / LATAM / Worldwide / EOR)


def table(path: Path, sheet: str = SHEET) -> SheetTable:
    return SheetTable(path, sheet, COLUMNS)


def _add_missing_columns(ws: Any) -> list[str]:
    """Append any column this version of the sheet needs but an older sheet lacks. Never moves data."""
    mapping = SheetTable(Path("unused"), SHEET, COLUMNS)._map(ws)
    if mapping is None:
        return []
    header_row, found = mapping
    added = []
    for col in COLUMNS:
        if col.field in found:
            continue
        index = ws.max_column + 1
        cell = ws.cell(header_row, index, col.header)
        template = ws.cell(header_row, index - 1)
        cell.font, cell.fill = copy(template.font), copy(template.fill)
        cell.alignment, cell.border = copy(template.alignment), copy(template.border)
        ws.column_dimensions[cell.column_letter].width = col.width
        if col.field in ("approved", "country", "market"):
            if col.field == "approved":
                options = "Sí,No"
            elif col.field == "country":
                options = ",".join(COUNTRY_OPTIONS)
            else:
                options = ",".join(MARKET_OPTIONS)
            dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
            dv.add(f"{cell.column_letter}{header_row + 1}:{cell.column_letter}500")
            ws.add_data_validation(dv)
        added.append(col.header)
    return added


def ensure_sheet(path: Path) -> bool:
    """Create the Postular sheet (with dropdowns) if missing. Returns True if created."""
    with get_workbook_lock(path):
        ensure_writable(path)
        wb = load_workbook(path)
        if SHEET in wb.sheetnames:
            if _add_missing_columns(wb[SHEET]):
                backup(path)
                wb.save(path)
            return False
        ws = wb.create_sheet(SHEET, 0)  # first tab: it is the daily entry point
        write_header(ws, [(c.field, c.header, c.width) for c in COLUMNS])
        letters = {c.field: ws.cell(1, i).column_letter for i, c in enumerate(COLUMNS, start=1)}
        for field, options in (("status", STATUSES), ("language", ["auto", "en", "fr"]), ("approved", ["Sí", "No"])):
            dv = DataValidation(type="list", formula1=f"\"{','.join(options)}\"", allow_blank=True)
            dv.add(f"{letters[field]}2:{letters[field]}500")
            ws.add_data_validation(dv)
        backup(path)
        wb.save(path)
        return True


def ensure_remote_sheet(path: Path) -> bool:
    """Create the 'Postular Remoto' sheet (same columns + dropdowns as Postular) if missing."""
    with get_workbook_lock(path):
        ensure_writable(path)
        wb = load_workbook(path)
        if REMOTE_SHEET in wb.sheetnames:
            if _add_missing_columns(wb[REMOTE_SHEET]):
                backup(path)
                wb.save(path)
            return False
        ws = wb.create_sheet(REMOTE_SHEET)
        write_header(ws, [(c.field, c.header, c.width) for c in COLUMNS])
        letters = {c.field: ws.cell(1, i).column_letter for i, c in enumerate(COLUMNS, start=1)}
        for field, options in (
            ("status", STATUSES),
            ("language", ["auto", "en", "fr", "es"]),
            ("approved", ["Sí", "No"]),
            ("employment_type", ["employee", "contractor", "EOR"]),
            ("market", MARKET_OPTIONS),
        ):
            dv = DataValidation(type="list", formula1=f"\"{','.join(options)}\"", allow_blank=True)
            dv.add(f"{letters[field]}2:{letters[field]}500")
            ws.add_data_validation(dv)
        backup(path)
        wb.save(path)
        return True


def ensure_columns(path: Path, sheet: str) -> list[str]:
    """Add the columns an existing sheet lacks (at the end, one backup). Returns the headers added."""
    with get_workbook_lock(path):
        ensure_writable(path)
        wb = load_workbook(path)
        added = _add_missing_columns(wb[sheet]) if sheet in wb.sheetnames else []
        if added:
            backup(path)
            wb.save(path)
        return added


def pending_rows(path: Path, only_row: int | None = None, require_description: bool = False,
                 sheet: str = SHEET) -> list[dict[str, Any]]:
    """Rows still to process. With `require_description`, rows whose pasted description is shorter than a
    real posting are left untouched (their status stays empty) so the user can paste it and run again."""
    rows = [r for r in table(path, sheet).rows() if (r.get("link") or r.get("description"))]
    if only_row is not None:
        return [r for r in rows if r["_row"] == only_row]
    todo = [r for r in rows if str(r.get("status") or "").strip().lower() in STATUS_TODO]
    if require_description:
        todo = [r for r in todo if len(str(r.get("description") or "").strip()) >= MIN_FULL_DESCRIPTION]
    return todo


def choose_language(row_value: object, jd_text: str) -> Language:
    """The posting's own language decides (French, Spanish, or English), unless the row forces one."""
    forced = str(row_value or "").strip().lower()
    if forced in {"en", "fr", "es"}:
        return forced  # type: ignore[return-value]
    if is_french_text(jd_text):
        return "fr"
    if is_spanish_text(jd_text):
        return "es"
    return "en"


MAX_PATH_CHARS = 200  # Windows stops at 260; leave room for the temp/backup suffixes


def _part(text: str, n: int) -> str:
    """'Tata Consultancy Services' -> 'Tata-Consultancy-Services' (at most n characters)."""
    return "-".join(w.capitalize() for w in slugify(text, n).split("-")) or "Unknown"


def cv_filename(prefix: str, lang: Language, company: str, role: str,
                company_chars: int = 30, role_chars: int = 40) -> str:
    kind = {"en": "Resume", "fr": "CV", "es": "CV_ES"}[lang]  # the ES file name says it is the Spanish one
    return f"{prefix}_{kind}_{_part(company, company_chars)}_{_part(role, role_chars)}.pdf"


DAY_FOLDER_PREFIX = "Resumenes"


def run_folder_name(today: date, run: int = 1) -> str:
    """'Resumenes 10-6' for the first run of the day, 'Resumenes 10-6 2' for the second..."""
    base = f"{DAY_FOLDER_PREFIX} {today.month}-{today.day}"
    return base if run <= 1 else f"{base} {run}"


def next_run_folder(output_dir: Path, today: date) -> Path:
    """The folder for a NEW run: the first 'Resumenes M-D [N]' that does not exist yet.

    It is only named here, not created: it appears when the first CV is written, so a run that
    produces nothing leaves no empty folder behind.
    """
    run = 1
    while (output_dir / run_folder_name(today, run)).exists():
        run += 1
    return output_dir / run_folder_name(today, run)


_PATH_LOCK = threading.Lock()


def bounded_paths(run_dir: Path, prefix: str, lang: Language, company: str, role: str) -> tuple[Path, Path]:
    """Folder and PDF paths inside `run_dir`, kept under MAX_PATH_CHARS by shortening the role, then
    the company. Two postings with the same company and role in one run get '-2', '-3'..."""
    base = str(run_dir.resolve())
    company_chars, role_chars = 30, 40
    while True:
        name = f"{_part(company, company_chars)}_{_part(role, role_chars)}"
        pdf_name = cv_filename(prefix, lang, company, role, company_chars, role_chars)
        if len(base) + len(name) + len(pdf_name) + 3 <= MAX_PATH_CHARS or (company_chars <= 8 and role_chars <= 8):
            break
        if role_chars > 12:
            role_chars -= 4
        elif company_chars > 8:
            company_chars -= 4
        else:
            role_chars = max(8, role_chars - 2)
    folder = run_dir / name
    n = 2
    while folder.exists():
        folder = run_dir / f"{name}-{n}"
        n += 1
    return folder, folder / pdf_name


@dataclass
class RowOutcome:
    row: int
    company: str
    role: str
    status: str
    detail: str
    cv_path: Path | None = None
    score: float | None = None
    master: str = ""  # which role master the resume started from, and why


JDFetcher = Callable[[str], JobDescription]


def process_row(
    row: dict[str, Any],
    *,
    path: Path,
    master: CVMaster,
    profile: CandidateProfile,
    requirements: RequirementsAgent,
    writer: ResumeWriterAgent,
    reviewer: HRReviewerAgent,
    output_dir: Path,
    store: ProfileStore | None = None,
    run_dir: Path | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    fetch: JDFetcher = fetch_job_description,
    renderer: Renderer = render_pdf,
    today: date | None = None,
    roles: list[Role] | None = None,
    masters_dir: Path | None = None,
    sheet_name: str = SHEET,
) -> RowOutcome:
    today = today or date.today()
    sheet = table(path, sheet_name)
    link = str(row.get("link") or "").strip()
    pasted = str(row.get("description") or "").strip()
    force = str(row.get("status") or "").strip().lower() == "forzar"

    # 1. Job description
    chile = is_chile(row.get("country"))
    summary_only = False
    if len(pasted) >= MIN_FULL_DESCRIPTION:
        jd = JobDescription(text=pasted, source="pasted in the sheet")
    else:
        try:
            jd = fetch(link)
        except JobDescriptionError as e:
            if len(pasted) >= MIN_SUMMARY:
                # A short summary is better than nothing, but the review will be less precise.
                jd = JobDescription(text=pasted, source="short summary pasted in the sheet")
                summary_only = True
            else:
                sheet.update(row["_row"], {"status": STATUS_NO_JD, "hr_notes": str(e), "processed": today})
                return RowOutcome(row["_row"], str(row.get("company") or ""), str(row.get("role") or ""),
                                  STATUS_NO_JD, str(e))

    company = str(row.get("company") or jd.company or "").strip()
    role = str(row.get("role") or jd.title or "").strip()
    location = str(row.get("location") or jd.location or "").strip()
    header = f"Company: {company}\nTitle: {role}\nLocation: {location}\n\n" if (company or role) else ""
    jd_text = header + jd.text
    details: dict[str, Any] = {}
    if chile:
        found = extract_details(jd.text)
        details = {"requires_residence": found.requires_residence, "contract": found.contract,
                   "salary_clp": found.salary_clp}
        remote = check_fully_remote(f"{location}\n{jd.text}")
        if not remote.fully_remote and not force:
            sheet.update(row["_row"], {"status": STATUS_DISCARDED, "company": company, "role": role,
                                       "hr_notes": remote.reason + " Pon Estado = Forzar para generar el CV igual.",
                                       "processed": today, **details})
            return RowOutcome(row["_row"], company, role, STATUS_DISCARDED, remote.reason)

    # 2. Requirements check (hard mismatches stop here unless the row says Forzar)
    excerpts = store.search(jd_text[:2000], k=6) if store is not None else []
    assessment = requirements.check(jd_text, profile, excerpts)
    company = company or assessment.company or "Unknown"
    role = role or assessment.role_title or "Role"
    location = location or assessment.location
    verify = [f"{r.requirement} ({r.evidence})" for r in assessment.unclear_must_haves]
    if assessment.should_stop and not force:
        reasons = "; ".join(r.requirement for r in assessment.hard_mismatches)
        sheet.update(row["_row"], {
            "status": STATUS_MISMATCH, "company": company, "role": role, "location": location,
            "hr_notes": f"No cumples: {reasons}. Pon Estado = Forzar para generar el CV igual.",
            "processed": today, **details,
        })
        return RowOutcome(row["_row"], company, role, STATUS_MISMATCH, reasons)

    # 3. Writer <-> HR reviewer loop, then PDF
    lang = choose_language(row.get("language"), jd.text)
    language_note = ""
    if chile and str(row.get("language") or "").strip().lower() not in {"en", "fr"}:
        lang = "es"  # a Chilean posting gets the Spanish resume (unless the row forces another language)
    if lang == "fr" and not master.has_language("fr"):
        lang, language_note = "en", LANGUAGE_FALLBACK_NOTE
    if lang == "es" and not master.has_language("es"):
        lang, language_note = "en", SPANISH_FALLBACK_NOTE
    # All CVs of one run go into one day folder (the caller passes it; alone, the first run's name).
    day_dir = run_dir or output_dir / run_folder_name(today)
    if chile:
        day_dir = day_dir / CHILE_FOLDER
    with _PATH_LOCK:
        folder, pdf = bounded_paths(day_dir, str(master.contact.get("file_prefix", "CV")),
                                    lang, company, role)
        folder.mkdir(parents=True, exist_ok=True)
    quebec = False if (chile or lang == "es") else detect_market(jd.text, location, company).is_quebec
    role_base, master_note = None, ""
    if roles:  # start from the master resume of the closest role, and say which and why
        picked = match_role(role, jd.text, spanish_roles(roles) if (chile or lang == "es") else roles)
        role_base = RoleBase(picked.role, load_master_content(masters_dir, picked.role) if masters_dir else "")
        master_note = f"{picked.role.name}. {picked.reason}"

    # Collect sibling CVs already generated today so near-identical CVs get flagged and regenerated.
    sibling_texts: list[tuple[str, str]] = []
    if day_dir.is_dir():
        from job_assistant.cv.checks import tailored_body
        from job_assistant.cv.content import ResumeContent

        for sib_json in day_dir.glob("*/resume_content.json"):
            if sib_json.parent == folder:
                continue
            try:
                sib_content = ResumeContent.model_validate_json(sib_json.read_text(encoding="utf-8"))
                sibling_texts.append((sib_json.parent.name, tailored_body(sib_content)))
            except Exception:
                continue

    result = generate_resume(jd_text, master, lang, writer, reviewer, pdf,
                             str(row.get("notes") or ""), max_rounds, renderer, quebec, role_base,
                             sibling_texts=sibling_texts or None)
    (folder / "job_description.txt").write_text(
        f"{link}\nSource: {jd.source}\n\n{jd_text}\n", encoding="utf-8"
    )
    if assessment.should_stop:
        verify = [f"NO CUMPLES: {r.requirement}" for r in assessment.hard_mismatches] + verify
    report = render_review_report(result, company, role, link, verify)
    if master_note:
        nl = chr(10)
        report = report.replace(
            f"{nl}## Notas del fiscalizador", f"{nl}**Master usado:** {master_note}{nl}{nl}## Notas del fiscalizador", 1
        )
    if summary_only:
        report = report.replace(
            "\n## Notas del fiscalizador",
            f"\n> **{SUMMARY_WARNING}**\n\n## Notas del fiscalizador",
            1,
        )
    review_path = folder / "revision_hr.md"
    review_path.write_text(report, encoding="utf-8")
    if not review_path.is_file() or review_path.stat().st_size == 0:
        raise RuntimeError(f"Send gate blocked: revision_hr.md was not written for {company} - {role}")
    # Machine-readable copies: let a CV be re-reviewed or audited later without regenerating it.
    (folder / "resume_content.json").write_text(result.content.model_dump_json(indent=2), encoding="utf-8")
    (folder / "hr_review.json").write_text(result.review.model_dump_json(indent=2), encoding="utf-8")

    # Send gate: only STATUS_READY if HR review passed (score >= 7/10) AND revision_hr.md exists.
    # Anything below 7/10 or failing goes to Estado = "Revisar" with the reviewer's notes.
    passed_gate = result.passed and result.review.scores.average() >= 7.0 and review_path.is_file()
    status = STATUS_READY if passed_gate else STATUS_REVIEW
    gaps = "; ".join(result.review.gaps_cannot_fix[:3])
    notes = result.review.notes_for_candidate + (f" Gaps: {gaps}." if gaps else "")
    if summary_only:
        notes = f"{SUMMARY_WARNING} {notes}"
    if language_note:
        notes = f"{language_note} {notes}"
    sheet.update(
        row["_row"],
        {
            "status": status, "company": company, "role": role, "location": location,
            "language": lang, "cv_file": pdf.name, "hr_score": result.review.scores.average(),
            "hr_notes": notes, "processed": today, "master_role": master_note or None, **details,
        },
        links={"cv_file": pdf.resolve().as_uri()},
    )
    return RowOutcome(row["_row"], company, role, status, notes, pdf, result.review.scores.average(), master_note)


# ---- audit: a strict second opinion on CVs the candidate is about to send ---------------------


@dataclass
class AuditOutcome:
    row: int
    company: str
    role: str
    status: str
    detail: str
    score: float | None = None
    passed: bool = False
    report: Path | None = None


def find_cv_folder(output_dir: Path, cv_file: str) -> Path | None:
    matches = sorted([*output_dir.glob(f"{DAY_FOLDER_PREFIX} */*/{cv_file}"),
                      *output_dir.glob(f"{DAY_FOLDER_PREFIX} */{CHILE_FOLDER}/*/{cv_file}")],
                     key=lambda m: m.stat().st_mtime)  # newest run wins
    matches += sorted((output_dir / "cv").glob(f"*/{cv_file}"))  # layout used before the day folders
    matches.sort(key=lambda m: m.stat().st_mtime)
    return matches[-1].parent if matches else None


def render_audit_report(review: Any, findings: list[Any], passed: bool, company: str, role: str,
                        reviewer_name: str) -> str:
    s = review.scores
    lines = [
        f"# Auditoría ({reviewer_name}): {role} @ {company}",
        "",
        f"**Resultado: {'LISTO PARA REVISIÓN FINAL' if passed else 'CON OBSERVACIONES'}** · promedio {s.average()}/10",
        "",
        "## Notas",
        "",
        review.notes_for_candidate,
        "",
        "## Puntajes",
        "",
        "| Criterio | Puntaje |",
        "| --- | --- |",
        f"| Cobertura de requisitos | {s.requirements_coverage} |",
        f"| Veracidad | {s.truthfulness} |",
        f"| Tono humano | {s.human_tone} |",
        f"| Claridad | {s.clarity} |",
        f"| Palabras clave ATS | {s.ats_keywords} |",
        f"| *Tu calce con la vacante (informativo)* | *{s.candidate_fit}* |",
        "",
        "## Observaciones",
        "",
        *([f"- [{i.severity}] {i.where}: {i.problem} → {i.fix}" + (f'  \n  > "{i.quote}"' if i.quote else "")
           for i in review.issues]
          + [f"- [{f.severity}] {f.problem} → {f.fix}" for f in findings] or ["- ninguna"]),
        "",
        "## Brechas que no puedes cubrir con la verdad",
        "",
        *([f"- {g}" for g in review.gaps_cannot_fix] or ["- ninguna"]),
        "",
        "## Preguntas probables en la entrevista",
        "",
        *[f"- {q}" for q in review.likely_interview_questions],
        "",
    ]
    return "\n".join(lines)


def audit_row(
    row: dict[str, Any],
    *,
    path: Path,
    master: CVMaster,
    reviewer: HRReviewerAgent,
    output_dir: Path,
    reviewer_name: str = "Claude",
) -> AuditOutcome:
    """Re-review a generated CV with `reviewer` and write the verdict into the sheet."""
    from job_assistant.cv.checks import run_checks
    from job_assistant.cv.content import ResumeContent

    company, role = str(row.get("company") or ""), str(row.get("role") or "")
    cv_file = str(row.get("cv_file") or "").strip()
    folder = find_cv_folder(output_dir, cv_file) if cv_file else None
    if folder is None or not (folder / "resume_content.json").exists():
        return AuditOutcome(row["_row"], company, role, "Sin datos",
                            "No encuentro el CV o su contenido guardado: regenera la fila (Estado = Regenerar).")
    content = ResumeContent.model_validate_json((folder / "resume_content.json").read_text(encoding="utf-8"))
    jd = (folder / "job_description.txt").read_text(encoding="utf-8")
    forced = str(row.get("language") or "").strip().lower()
    chile = is_chile(row.get("country"))
    lang: Language = forced if forced in {"en", "fr", "es"} else ("es" if chile else "en")  # type: ignore[assignment]
    if lang in {"fr", "es"} and not master.has_language(lang):
        lang = "en"
    quebec = False if chile else detect_market(jd, str(row.get("location") or ""), company).is_quebec
    try:
        from pypdf import PdfReader

        pages: int | None = len(PdfReader(str(folder / cv_file)).pages)
    except Exception:
        pages = None
    findings = run_checks(content, lang, master.source_text(lang), jd, pages, quebec, master)
    review = reviewer.review(jd, content, master, lang, findings)

    from job_assistant.agents.hr_reviewer import passes

    ok = passes(review, findings)
    report = folder / "audit_claude.md"
    report.write_text(render_audit_report(review, findings, ok, company, role, reviewer_name), encoding="utf-8")
    gaps = "; ".join(review.gaps_cannot_fix[:3])
    notes = f"Auditoría {reviewer_name} {review.scores.average()}/10: {review.notes_for_candidate}"
    status = STATUS_READY if (ok and review.scores.average() >= 7.0) else STATUS_REVIEW
    table(path).update(row["_row"], {
        "status": status, "hr_score": review.scores.average(),
        "hr_notes": notes + (f" Gaps: {gaps}." if gaps else ""),
    })
    return AuditOutcome(row["_row"], company, role, status, notes, review.scores.average(), ok, report)

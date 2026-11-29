from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from openpyxl import load_workbook

from job_assistant.agents.hr_reviewer import HRReview, Scores
from job_assistant.agents.requirements_agent import Requirement, RequirementsAssessment
from job_assistant.cv import postular
from job_assistant.cv.content import Bullet, JobBullets, ResumeContent
from job_assistant.cv.jd import JobDescription
from job_assistant.cv.master import load_master
from job_assistant.profile.candidate import CandidateProfile
from job_assistant.tracker.template import create_tracker_template

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
JD = ("Senior Java Developer. We need Java, Spring Boot, Apache Kafka, PostgreSQL and Docker. " * 3)
TODAY = date(2026, 10, 1)
PROFILE = CandidateProfile(name="Alex", title="Dev", years_experience=12, skills=["Java"])


_DISTINCT_FOCUSES = [
    ("payments platform reliability", "improved high-volume transaction throughput and daily batch reporting cycles"),
    ("claims workflow stability", "streamlined policy processing pipelines and automated nightly reconciliation"),
    ("treasury reporting schedules", "delivered automated quarterly filing workflows and partner data feeds"),
    ("customer onboarding services", "refined account verification stages and reduced manual back-office handoffs"),
    ("ledger reconciliation tools", "standardized multi-currency balance checks and end-of-day summary exports"),
    ("merchant settlement pipelines", "accelerated payout batch processing and exception resolution dashboards"),
    ("core banking operations", "modernized scheduled posting runs and production incident runbooks"),
    ("order routing services", "stabilized high-throughput execution queues and operational telemetry"),
    ("underwriting calculation engine", "refactored legacy rating workflows into maintainable modular services"),
    ("notification dispatch system", "consolidated outbound alert channels and daily delivery monitoring"),
]


class FakeWriter:
    def __init__(self, idx: int = 0) -> None:
        self._idx = idx % len(_DISTINCT_FOCUSES)

    def write(self, *args: Any, **kw: Any) -> ResumeContent:
        topic, detail = _DISTINCT_FOCUSES[self._idx]
        return ResumeContent(
            title=f"Senior Java Developer — {topic.title()}",
            summary=f"Java developer with 12 years focused on {topic}; {detail}.",
            competencies=["Java", "Spring Boot", "Apache Kafka", "PostgreSQL", "Docker"],
            experience=[
                JobBullets(job_id="bank", bullets=[
                    Bullet(lead=f"Delivered {topic}", rest=f"and {detail}."),
                ]),
                JobBullets(job_id="insurer", bullets=[
                    Bullet(lead=f"Supported {topic}", rest=f"while coordinating {detail}."),
                ]),
            ],
            tools=["Java", "Spring Boot", "Apache Kafka", "PostgreSQL", "Docker"],
            methodologies=["Agile"],
        )


def review(score: int = 9, fit: int = 8) -> HRReview:
    return HRReview(
        scores=Scores(requirements_coverage=score, truthfulness=score, human_tone=score,
                      clarity=score, ats_keywords=score, candidate_fit=fit),
        issues=[], gaps_cannot_fix=["Kubernetes"],
        likely_interview_questions=["Tell me about Kafka."], notes_for_candidate="Buen calce.",
    )


class FakeReviewer:
    def review(self, *args: Any, **kw: Any) -> HRReview:
        return review(9)


class FakeRequirements:
    def check(self, *args: Any, **kw: Any) -> RequirementsAssessment:
        return RequirementsAssessment(
            company="Acme", role_title="Senior Java Developer", location="Toronto, ON",
            requirements=[Requirement(requirement="Java", kind="must_have", status="met", evidence="e")],
        )


def fake_render(html: str, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return 2


def test_concurrent_row_processing(tmp_path: Path) -> None:
    (tmp_path / "cv_master.toml").write_bytes((EXAMPLES / "cv_master.example.toml").read_bytes())
    master = load_master(tmp_path, allow_example=True)

    sheet_path = create_tracker_template(tmp_path / "tracker.xlsx")
    postular.ensure_sheet(sheet_path)

    table = postular.table(sheet_path)
    for i in range(1, 11):
        table.append({"link": f"https://company{i}.com/job", "company": f"Company {i}", "role": "Java Dev"})

    rows = postular.pending_rows(sheet_path)
    assert len(rows) == 10

    def process(r: dict[str, Any]) -> postular.RowOutcome:
        company_idx = int(r["company"].split()[-1]) - 1
        return postular.process_row(
            r, path=sheet_path, master=master, profile=PROFILE,
            requirements=FakeRequirements(),  # type: ignore[arg-type]
            writer=FakeWriter(idx=company_idx),  # type: ignore[arg-type]
            reviewer=FakeReviewer(),  # type: ignore[arg-type]
            output_dir=tmp_path / "out",
            fetch=lambda url: JobDescription(text=JD, title="Java Dev"),
            renderer=fake_render, today=TODAY,
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process, rows))

    assert len(results) == 10
    assert all(res.status == postular.STATUS_READY for res in results)

    # Verify that all 10 rows in tracker.xlsx were written cleanly without corruption
    saved_rows = table.rows()
    assert len(saved_rows) == 10
    for r in saved_rows:
        assert r["status"] == postular.STATUS_READY
        assert r["company"].startswith("Company ")

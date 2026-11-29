"""
tests/test_predictor.py

Comprehensive Test Suite for CampusPe AI/ML Internship Technical Assignment.
Validates:
  1. Standard suitable prediction output.
  2. Partially suitable prediction with missing mandatory competencies.
  3. Unsuitable classification for unrelated non-tech domains.
  4. Separation of missing experience info vs confirmed mismatch.
  5. Separation of missing qualification info vs confirmed mismatch.
  6. Empty inputs, pure whitespace, and malformed strings.
  7. Unseen skills, unfamiliar job roles, and exotic keywords.
  8. Strict JSON serializability across all outputs.
  9. PDF extraction integration with pypdf.
"""

import io
import json
import os
import sys
from datetime import date
import pytest
import pypdf

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predictor import predict
from src.parser import (
    extract_text_from_pdf,
    assess_experience,
    assess_qualification,
    extract_experience_years,
    extract_accepted_qualifications,
    extract_candidate_qualifications,
    assess_qualification_alternatives,
    extract_candidate_experience,
    extract_employment_date_ranges,
    extract_job_experience_requirement,
    calculate_experience_duration,
)
from src.skills_extractor import match_skills

def test_predict_standard_suitable():
    resume = """
    Aarav Sharma | aarav@example.com | (+91) 9876543210
    SUMMARY:
    Experienced Machine Learning Engineer with 3.5 years of industry experience building predictive models.
    TECHNICAL SKILLS:
    Python, Scikit-learn, PyTorch, SQL, Pandas, NumPy, Machine Learning, Docker, Git
    EXPERIENCE:
    ML Engineer at TechCorp (3.5 years):
    - Trained regression and classification models in Python and Scikit-learn.
    - Automated SQL database pipelines and deployed microservices with Docker.
    EDUCATION:
    B.Tech in Computer Science
    """
    
    jd = """
    JOB TITLE: Machine Learning Engineer
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience in machine learning.
    - Mandatory Core Competencies: Python, Machine Learning, SQL.
    - Educational Qualification: Minimum B.Tech in Computer Science.
    DESIRED SKILLS:
    - PyTorch, Docker, Git, Scikit-learn.
    """
    
    res = predict(resume, jd)
    assert isinstance(res, dict)
    assert res["suitability"] == "Suitable"
    assert res["matching_score"] >= 70.0
    assert "python" in res["matched_skills"]
    assert "sql" in res["matched_skills"]
    assert len(res["missing_mandatory_requirements"]) == 0
    assert res["experience_assessment"]["status"] == "confirmed_match"
    assert res["qualification_assessment"]["status"] == "confirmed_match"
    # Ensure JSON serializable
    serialized = json.dumps(res)
    assert len(serialized) > 0

def test_predict_missing_mandatory_skill():
    resume = """
    Priya Patel | priya@example.com
    SUMMARY: Frontend developer with 3 years experience in JavaScript and React.
    TECHNICAL SKILLS: JavaScript, React, HTML/CSS, Git, Tailwind CSS
    EXPERIENCE: Frontend Developer (3.0 years): Built client dashboards.
    EDUCATION: BCA
    """
    
    jd = """
    JOB TITLE: Full Stack React & Python Developer
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience.
    - Mandatory Core Competencies: Python, React, PostgreSQL.
    - Educational Qualification: Minimum BCA or B.Tech.
    """
    
    res = predict(resume, jd)
    assert res["suitability"] in ["Partially Suitable", "Unsuitable"]
    assert res["matching_score"] < 75.0
    assert "python" in res["missing_mandatory_requirements"]
    assert "postgresql" in res["missing_mandatory_requirements"]
    assert "react" in res["matched_skills"]

def test_predict_unsuitable_non_tech():
    resume = """
    Suresh Kumar | suresh@example.com
    SUMMARY: Senior Hospital Nurse with 8 years of patient care experience.
    SKILLS: Patient Care, Clinical Care, Nursing, Healthcare Records
    EXPERIENCE: Staff Nurse at General Hospital (8.0 years).
    EDUCATION: B.Sc Nursing
    """
    
    jd = """
    JOB TITLE: Senior Kubernetes & Cloud Infrastructure Engineer
    MANDATORY REQUIREMENTS:
    - Minimum 5.0 years experience in cloud infrastructure.
    - Mandatory Core Competencies: Docker, Kubernetes, Linux, AWS.
    - Educational Qualification: Minimum B.Tech in Computer Science.
    """
    
    res = predict(resume, jd)
    assert res["suitability"] == "Unsuitable"
    assert res["matching_score"] <= 38.0
    assert len(res["matched_skills"]) == 0
    assert len(res["missing_mandatory_requirements"]) >= 3

def test_distinguish_missing_experience_information():
    # Resume does not specify years of experience
    resume = """
    Sneha Rao | sneha@example.com
    SUMMARY: Software contributor with experience in Python and SQL projects.
    TECHNICAL SKILLS: Python, SQL, Git, Linux
    EXPERIENCE:
    Project Contributor:
    - Built database scripts and processed log records (duration unstated).
    EDUCATION: MCA
    """
    
    jd = """
    JOB TITLE: Junior Software Developer
    MANDATORY REQUIREMENTS:
    - Minimum 1.0 years experience.
    - Mandatory Core Competencies: Python, SQL.
    - Educational Qualification: Minimum MCA or B.Tech.
    """
    
    res = predict(resume, jd)
    exp = res["experience_assessment"]
    assert exp["status"] == "information_missing"
    assert exp["candidate_experience_years"] is None
    assert "not explicitly specified" in exp["assessment"]

def test_distinguish_missing_education_information():
    # Resume omits education
    resume = """
    Vikram Roy | vikram@example.com
    SUMMARY: Python engineer with 4 years experience.
    TECHNICAL SKILLS: Python, SQL, REST APIs, Git
    EXPERIENCE: Software Developer (4.0 years).
    """
    
    jd = """
    JOB TITLE: Python Developer
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience.
    - Mandatory Core Competencies: Python, SQL.
    - Educational Qualification: Minimum B.Tech.
    """
    
    res = predict(resume, jd)
    qual = res["qualification_assessment"]
    assert qual["status"] == "information_missing"
    assert qual["candidate_qualification"] is None

def test_empty_and_whitespace_inputs():
    res1 = predict("", "")
    assert res1["suitability"] == "Unsuitable"
    assert res1["matching_score"] == 0.0
    
    res2 = predict("   \n\t  ", "Valid job description requiring Python.")
    assert res2["suitability"] == "Unsuitable"
    assert res2["matching_score"] == 0.0
    
    res3 = predict("Valid resume with Python.", "   ")
    assert res3["suitability"] == "Unsuitable"
    assert res3["matching_score"] == 0.0

def test_unseen_skills_and_novel_roles():
    # Model should gracefully handle unfamiliar keywords and exotic tech stacks
    resume = """
    Zara Chen | zara@example.com
    SUMMARY: Quantum Algorithm Researcher with 3 years experience in Qiskit and Cirq.
    TECHNICAL SKILLS: Qiskit, Cirq, Quantum Computing, Python, Mathematical Physics
    EXPERIENCE: Research Associate (3.0 years): Modeled quantum circuits.
    EDUCATION: M.Sc in Quantum Information
    """
    
    jd = """
    JOB TITLE: Quantum Computing Scientist
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience in quantum algorithms.
    - Mandatory Core Competencies: Python, Quantum Computing.
    - Educational Qualification: Minimum M.Sc.
    DESIRED SKILLS: Qiskit, Cirq.
    """
    
    res = predict(resume, jd)
    assert isinstance(res, dict)
    assert "matching_score" in res
    assert res["matching_score"] >= 0.0
    assert res["suitability"] in ["Suitable", "Partially Suitable", "Unsuitable"]

def test_pdf_input_support():
    # Create an in-memory PDF using pypdf
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    
    # We can pass plain text or real PDF bytes
    buffer = io.BytesIO()
    writer.write(buffer)
    buffer.seek(0)
    
    # Test text extraction does not crash on empty / blank PDF
    extracted = extract_text_from_pdf(buffer)
    assert isinstance(extracted, str)
    
    # Test predict function with bytes buffer
    res = predict(buffer, "Job description requiring Python and Machine Learning.")
    assert isinstance(res, dict)
    assert "matching_score" in res


def test_multiple_qualification_alternatives_match_mca():
    jd = "Educational Qualification: BE / B.Tech / M.Tech / ME / MCA"
    accepted, status = extract_accepted_qualifications(jd)
    candidate, candidate_status = extract_candidate_qualifications("MCA student with Python skills")
    assessment = assess_qualification_alternatives(candidate, candidate_status, accepted, status)
    assert accepted == ["BE", "B.TECH", "M.TECH", "ME", "MCA"]
    assert assessment["status"] == "confirmed_match"
    assert assessment["matched_qualification"] == "MCA"


@pytest.mark.parametrize(
    ("candidate_text", "jd", "expected_status"),
    [
        ("Education: B.Tech in Computer Science", "Qualification: BE / B.Tech / MCA", "confirmed_match"),
        ("Education: B.Sc Computer Science", "Qualification: BE / B.Tech / MCA", "confirmed_mismatch"),
        ("Education: MCA", "Job description for a Python developer", "no_explicit_requirement"),
    ],
)
def test_qualification_matching_cases(candidate_text, jd, expected_status):
    candidate, candidate_status = extract_candidate_qualifications(candidate_text)
    accepted, accepted_status = extract_accepted_qualifications(jd)
    assessment = assess_qualification_alternatives(candidate, candidate_status, accepted, accepted_status)
    assert assessment["status"] == expected_status


def test_experience_explicit_fresher_and_student_states():
    assert extract_experience_years("Fresher with no professional work experience") == (0.0, "explicit_zero")
    assert extract_experience_years("MCA student with Python and Java skills") == (None, "missing")


def test_explicit_work_and_internship_experience():
    assert extract_experience_years("Worked as a software developer for 2 years")[0] == 2.0
    internship, status = extract_experience_years("Completed a 3-month software development internship")
    assert status == "internship"
    assert internship == 0.25

def test_json_serializability_full_spec():
    resume = "Candidate with Python, SQL, Docker, 2.5 years experience. MCA degree."
    jd = "Role requiring Python, SQL, Docker, 2 years exp, MCA degree."
    res = predict(resume, jd)
    
    # Verify all expected keys
    expected_keys = [
        "matching_score",
        "suitability",
        "matched_skills",
        "missing_mandatory_requirements",
        "experience_assessment",
        "qualification_assessment",
        "prediction_explanation"
    ]
    for key in expected_keys:
        assert key in res
        
    # Must be 100% JSON serializable
    dumped = json.dumps(res)
    loaded = json.loads(dumped)
    assert loaded["matching_score"] == res["matching_score"]
    assert loaded["suitability"] == res["suitability"]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("2 years of experience", 2.0),
        ("3.5 years professional experience", 3.5),
        ("Total experience: 4 years", 4.0),
        ("Worked as a Python Developer for 2 years", 2.0),
    ],
)
def test_explicit_candidate_duration_formats(text, value):
    candidate = extract_candidate_experience(text)
    assert candidate["professional_years"] == value
    assert candidate["status"] == "detected"


def test_explicit_month_experience_is_internship_only():
    candidate = extract_candidate_experience("Completed a 6-month internship")
    assert candidate["status"] == "internship"
    assert candidate["professional_years"] == 0.0
    assert candidate["internship_years"] == 0.5


def test_employment_date_ranges_and_ongoing_current_date():
    resume = """
    PROFESSIONAL EXPERIENCE
    Python Developer | January 2023 – December 2024
    Software Analyst | Jan 2022 – Present
    """
    result = extract_employment_date_ranges(resume, date(2025, 1, 31))
    duration, _ = calculate_experience_duration(result["professional"], date(2025, 1, 31))
    assert duration == 3.08
    assert result["professional_years"] == 3.08
    assert result["approximate"] is True


def test_overlapping_employment_periods_not_double_counted():
    intervals = [
        (date(2022, 1, 1), date(2023, 12, 31)),
        (date(2023, 1, 1), date(2024, 6, 30)),
    ]
    duration, _ = calculate_experience_duration(intervals, date(2024, 6, 30))
    assert duration == 2.5


def test_academic_project_dates_are_not_employment():
    resume = """
    EDUCATION
    MCA 2020 - 2023
    PROJECTS
    Python Web App 2022 - 2023
    """
    candidate = extract_candidate_experience(resume, date(2025, 1, 1))
    assert candidate["status"] == "missing"
    assert candidate["professional_years"] is None


def test_student_without_experience_is_missing_not_zero():
    candidate = extract_candidate_experience("MCA student with knowledge of Python and Java")
    assert candidate["status"] == "missing"
    assert candidate["professional_years"] is None


def test_fresher_explicit_zero():
    candidate = extract_candidate_experience("Fresher. No professional work experience.")
    assert candidate["status"] == "explicit_zero"
    assert candidate["professional_years"] == 0.0


@pytest.mark.parametrize(
    ("jd", "status"),
    [
        ("Minimum 2 years of experience", "detected"),
        ("At least 3 years professional experience", "detected"),
        ("1-2 years of relevant experience", "range"),
        ("2+ years in Python development", "detected"),
    ],
)
def test_jd_experience_requirements(jd, status):
    requirement = extract_job_experience_requirement(jd)
    assert requirement["status"] == status


def test_jd_preferred_and_no_requirement():
    preferred = extract_job_experience_requirement("Experience is preferred but not mandatory")
    no_requirement = extract_job_experience_requirement("Freshers are welcome")
    assert preferred["status"] == "preferred"
    assert no_requirement["status"] == "no_requirement"


def test_candidate_unknown_jd_requirement_assessment():
    result = predict(
        "MCA student with knowledge of Python",
        "Minimum 1 year of professional experience",
    )
    exp = result["experience_assessment"]
    assert exp["status"] == "information_missing"
    assert exp["candidate_experience_years"] is None

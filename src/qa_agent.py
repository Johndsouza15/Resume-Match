"""
src/qa_agent.py

QA Agent – CampusPe AI/ML Internship Technical Assignment.
Comprehensive integration tests covering all QA requirements from the assignment spec.

Tests:
    1. Model loading verification
    2. Empty string inputs
    3. Whitespace-only inputs
    4. Invalid / blank PDF bytes
    5. Unseen exotic skills
    6. Unfamiliar / novel job roles
    7. Missing qualifications in resume
    8. JSON serialization across all scenarios
    9. Prediction consistency (determinism)
    10. Matching score range validation
    11. Required output keys verification
    12. Suitability label validation
    13. Distinction of missing info vs confirmed mismatch
    14. Streamlit app.py import and syntax check

Each test prints PASS / FAIL with the actual result. No results are fabricated.
"""

import io
import json
import os
import sys
import traceback

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TEMP", "/tmp"), "mplcache"))

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
REQUIRED_KEYS = [
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "experience_assessment",
    "qualification_assessment",
    "prediction_explanation",
]
VALID_SUITABILITY = {"Suitable", "Partially Suitable", "Unsuitable"}

results_log = []


def record(test_name, status, detail=""):
    tag = f"[{status}]"
    line = f"{tag:<8} {test_name}"
    if detail:
        line += f"\n         → {detail}"
    results_log.append((status, test_name, detail))
    print(line)


def assert_keys(res, test_name):
    for k in REQUIRED_KEYS:
        if k not in res:
            record(test_name, FAIL, f"Missing key: '{k}'")
            return False
    return True


def assert_json(res, test_name):
    try:
        dumped = json.dumps(res)
        reloaded = json.loads(dumped)
        assert reloaded["matching_score"] == res["matching_score"]
        return True
    except Exception as e:
        record(test_name, FAIL, f"JSON serialization error: {e}")
        return False


# ---------------------------------------------------------------------------
# TEST 1: Model loading
# ---------------------------------------------------------------------------
def test_model_loading():
    name = "Model Loading"
    try:
        from src.predict import load_artifacts
        pipeline, model = load_artifacts()
        assert pipeline is not None, "pipeline is None"
        assert model is not None, "model is None"
        assert hasattr(model, "predict"), "model missing predict()"
        assert hasattr(model, "predict_proba"), "model missing predict_proba()"
        classes = list(model.classes_)
        assert "Suitable" in classes, f"'Suitable' not in classes: {classes}"
        assert "Partially Suitable" in classes, f"'Partially Suitable' not in classes: {classes}"
        assert "Unsuitable" in classes, f"'Unsuitable' not in classes: {classes}"
        record(name, PASS, f"Classes: {classes}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 2: Empty string inputs
# ---------------------------------------------------------------------------
def test_empty_inputs():
    from src.predict import predict

    # Both empty
    name = "Empty Inputs – both empty strings"
    try:
        res = predict("", "")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] == "Unsuitable", f"Expected Unsuitable, got {res['suitability']}"
            assert res["matching_score"] == 0.0, f"Expected 0.0, got {res['matching_score']}"
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    # Empty resume, valid JD
    name = "Empty Inputs – empty resume"
    try:
        res = predict("", "Machine Learning Engineer role requiring Python and 2 years experience.")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] == "Unsuitable"
            assert res["matching_score"] == 0.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    # Valid resume, empty JD
    name = "Empty Inputs – empty job description"
    try:
        res = predict("Python developer with 3 years experience. MCA degree. Skills: Python, SQL.", "")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] == "Unsuitable"
            assert res["matching_score"] == 0.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 3: Whitespace-only inputs
# ---------------------------------------------------------------------------
def test_whitespace_inputs():
    from src.predict import predict

    name = "Whitespace Inputs – tabs and newlines only"
    try:
        res = predict("   \n\n\t  ", "   \t  ")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] == "Unsuitable"
            assert res["matching_score"] == 0.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    name = "Whitespace Inputs – whitespace resume, valid JD"
    try:
        res = predict("   \n   ", "Role requiring Python, ML. Minimum 2 years experience. MCA degree required.")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["matching_score"] == 0.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 4: Invalid / blank PDF bytes
# ---------------------------------------------------------------------------
def test_invalid_pdf():
    from src.predict import predict
    from src.parser import extract_text_from_pdf
    import pypdf

    # Blank PDF (valid structure but no text)
    name = "Invalid PDF – blank valid PDF (empty page)"
    try:
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buffer = io.BytesIO()
        writer.write(buffer)
        buffer.seek(0)

        extracted = extract_text_from_pdf(buffer)
        assert isinstance(extracted, str), "extract_text_from_pdf did not return str"

        buffer.seek(0)
        res = predict(buffer, "Machine Learning Engineer. Mandatory: Python, ML. 2 years exp. B.Tech required.")
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            # Blank PDF yields empty text — should return Unsuitable with score=0
            assert res["matching_score"] == 0.0, f"Expected 0.0 for blank PDF, got {res['matching_score']}"
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}, extracted='{extracted[:40]}'")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    # Garbage bytes — not a valid PDF
    name = "Invalid PDF – corrupt bytes"
    try:
        garbage = b"This is not a PDF file at all! \x00\xFF\xFE garbage bytes."
        buf = io.BytesIO(garbage)
        extracted = extract_text_from_pdf(buf)
        assert isinstance(extracted, str), "extract_text_from_pdf did not return str for garbage input"
        # Should either return empty or an error marker — not raise an exception
        record(name, PASS, f"Returned string of length {len(extracted)}: '{extracted[:60]}'")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 5: Unseen exotic skills
# ---------------------------------------------------------------------------
def test_unseen_skills():
    from src.predict import predict

    name = "Unseen Skills – exotic/fictional tech stack"
    resume = """
    Dr. Zara Chen | zara@example.com
    SUMMARY: Quantum Computing Researcher with 4 years experience.
    TECHNICAL SKILLS: Qiskit, Cirq, PennyLane, QuTiP, Braket SDK, Quantum ESPRESSO,
                      NeuroSynaptic AI Engine v3, HyperGraph Neural Mesh, Zetheron SDK
    EXPERIENCE: Quantum Algorithm Researcher (4.0 years) at QuantumTech Labs.
    EDUCATION: Ph.D. in Quantum Information Science
    """
    jd = """
    JOB TITLE: Quantum Computing Scientist
    MANDATORY REQUIREMENTS:
    - Minimum 3.0 years experience in quantum algorithms.
    - Mandatory Core Competencies: Python, Quantum Computing.
    - Educational Qualification: Minimum M.Sc or Ph.D.
    DESIRED SKILLS: Qiskit, Cirq.
    """
    try:
        res = predict(resume, jd)
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] in VALID_SUITABILITY
            assert 0.0 <= res["matching_score"] <= 100.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}, matched={res['matched_skills']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 6: Unfamiliar / novel job role
# ---------------------------------------------------------------------------
def test_unfamiliar_role():
    from src.predict import predict

    name = "Unfamiliar Role – Metaverse Infrastructure Architect"
    resume = """
    Alex Rivera | alex@example.com
    SUMMARY: Cloud and DevOps engineer with 5 years experience.
    TECHNICAL SKILLS: Python, Docker, Kubernetes, AWS, Terraform, Linux, CI/CD
    EXPERIENCE: Platform Engineer (5.0 years) at CloudSys.
    EDUCATION: B.Tech in Computer Science
    """
    jd = """
    JOB TITLE: Metaverse Infrastructure Architect & XR Platform Lead
    MANDATORY REQUIREMENTS:
    - Minimum 4.0 years experience building distributed XR infrastructure.
    - Mandatory Core Competencies: Python, Docker, Kubernetes.
    - Educational Qualification: Minimum B.Tech.
    DESIRED SKILLS: WebXR, OpenXR, Spatial Computing, Unreal Engine Nanite.
    """
    try:
        res = predict(resume, jd)
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            assert res["suitability"] in VALID_SUITABILITY
            assert 0.0 <= res["matching_score"] <= 100.0
            record(name, PASS, f"score={res['matching_score']}, label={res['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 7: Missing qualifications in resume
# ---------------------------------------------------------------------------
def test_missing_qualifications():
    from src.predict import predict

    name = "Missing Qualifications – no degree mentioned"
    resume = """
    Riya Mehta | riya@example.com
    SUMMARY: Python and ML practitioner with 3 years experience.
    TECHNICAL SKILLS: Python, Machine Learning, Scikit-learn, SQL, Pandas
    EXPERIENCE: Data Analyst (3.0 years) at DataDriven Inc.
    """
    jd = """
    JOB TITLE: Junior Data Scientist
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience.
    - Mandatory Core Competencies: Python, Machine Learning, SQL.
    - Educational Qualification: Minimum B.Tech or MCA.
    """
    try:
        res = predict(resume, jd)
        ok = assert_keys(res, name) and assert_json(res, name)
        if ok:
            qual = res["qualification_assessment"]
            assert qual["status"] in ("information_missing", "confirmed_mismatch", "confirmed_match")
            # With no degree mentioned, should be information_missing
            assert qual["status"] == "information_missing", \
                f"Expected information_missing for missing degree, got {qual['status']}"
            assert qual["candidate_qualification"] is None
            record(name, PASS, f"qual_status={qual['status']}, score={res['matching_score']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    name = "Missing Qualifications – clearly unsuitable degree (B.Com for ML role)"
    resume2 = """
    Pradeep Goyal | pradeep@example.com
    SUMMARY: Finance graduate seeking career change.
    TECHNICAL SKILLS: MS Excel, Tally, Bookkeeping, Budgeting
    EXPERIENCE: Accounts Executive (3.0 years).
    EDUCATION: B.Com (Bachelor of Commerce)
    """
    jd2 = """
    JOB TITLE: Machine Learning Engineer
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience in ML.
    - Mandatory Core Competencies: Python, Machine Learning, SQL.
    - Educational Qualification: Minimum B.Tech or MCA in Computer Science.
    """
    try:
        res2 = predict(resume2, jd2)
        ok = assert_keys(res2, name) and assert_json(res2, name)
        if ok:
            assert res2["suitability"] == "Unsuitable", \
                f"Expected Unsuitable for B.Com → ML, got {res2['suitability']}"
            record(name, PASS, f"score={res2['matching_score']}, label={res2['suitability']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 8: JSON serialization – comprehensive
# ---------------------------------------------------------------------------
def test_json_serialization_all_scenarios():
    from src.predict import predict

    scenarios = [
        ("JSON – Strong Match", "Python ML Engineer, 4 years, MCA degree, Scikit-learn, Docker, SQL, Git.",
         "Role: ML Engineer. Mandatory: Python, ML, SQL. Minimum 2 years. MCA or B.Tech required."),
        ("JSON – Partial Match", "Python developer, 1.5 years, BCA degree. Skills: Python, Django, REST APIs.",
         "Role: Backend + ML. Mandatory: Python, ML, SQL. 2 years min. MCA required."),
        ("JSON – Unsuitable", "Sales Executive, 6 years CRM experience. Skills: Salesforce, MS Office.",
         "Role: DevOps Engineer. Mandatory: Docker, Kubernetes, Linux. B.Tech required. 4 years min."),
    ]
    for scenario_name, resume_text, jd_text in scenarios:
        try:
            res = predict(resume_text, jd_text)
            dumped = json.dumps(res)
            reloaded = json.loads(dumped)
            assert reloaded["matching_score"] == res["matching_score"]
            assert reloaded["suitability"] == res["suitability"]
            assert isinstance(reloaded["matched_skills"], list)
            assert isinstance(reloaded["missing_mandatory_requirements"], list)
            assert isinstance(reloaded["experience_assessment"], dict)
            assert isinstance(reloaded["qualification_assessment"], dict)
            assert isinstance(reloaded["prediction_explanation"], str)
            record(scenario_name, PASS,
                   f"score={res['matching_score']}, label={res['suitability']}, json_len={len(dumped)}")
        except Exception as e:
            record(scenario_name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 9: Prediction consistency (determinism)
# ---------------------------------------------------------------------------
def test_prediction_consistency():
    from src.predict import predict

    name = "Prediction Consistency – same input yields identical output"
    resume = """
    Ajay Nair | ajay@example.com
    SUMMARY: Software engineer with 2.5 years Python and ML experience.
    TECHNICAL SKILLS: Python, Machine Learning, SQL, Pandas, Scikit-learn, Git
    EXPERIENCE: Software Developer (2.5 years).
    EDUCATION: MCA
    """
    jd = """
    JOB TITLE: Junior Data Scientist
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience.
    - Mandatory Core Competencies: Python, Machine Learning, SQL.
    - Educational Qualification: Minimum MCA or B.Tech.
    """
    try:
        res1 = predict(resume, jd)
        res2 = predict(resume, jd)
        res3 = predict(resume, jd)
        assert res1["matching_score"] == res2["matching_score"] == res3["matching_score"], \
            f"Non-deterministic score: {res1['matching_score']}, {res2['matching_score']}, {res3['matching_score']}"
        assert res1["suitability"] == res2["suitability"] == res3["suitability"], \
            f"Non-deterministic label: {res1['suitability']}, {res2['suitability']}, {res3['suitability']}"
        assert res1["matched_skills"] == res2["matched_skills"] == res3["matched_skills"]
        record(name, PASS, f"score={res1['matching_score']}, label={res1['suitability']} (3/3 consistent)")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 10: Matching score range validation
# ---------------------------------------------------------------------------
def test_score_range():
    from src.predict import predict

    name = "Score Range – all predictions within [0, 100]"
    test_pairs = [
        ("Python ML Engineer, 4 yrs, MCA. Scikit-learn, SQL, Docker.",
         "ML Engineer. Mandatory: Python, ML, SQL. 2 yrs. MCA required."),
        ("Fresher. No experience. Skills: Java, Spring Boot.",
         "Senior DevOps: Docker, Kubernetes, Linux, AWS. 7 years. B.Tech required."),
        ("", "Some job description."),
        ("Some resume.", ""),
    ]
    all_ok = True
    for i, (r, j) in enumerate(test_pairs):
        try:
            res = predict(r, j)
            sc = res["matching_score"]
            if not (0.0 <= sc <= 100.0):
                record(f"{name} (pair {i+1})", FAIL, f"Score out of range: {sc}")
                all_ok = False
        except Exception as e:
            record(f"{name} (pair {i+1})", FAIL, traceback.format_exc(limit=3))
            all_ok = False
    if all_ok:
        record(name, PASS, "All 4 test pairs produced scores in [0, 100]")


# ---------------------------------------------------------------------------
# TEST 11: Streamlit app.py syntax check
# ---------------------------------------------------------------------------
def test_streamlit_syntax():
    import py_compile
    name = "Streamlit app.py – syntax check"
    app_path = os.path.join(PROJECT_ROOT, "app.py")
    try:
        py_compile.compile(app_path, doraise=True)
        record(name, PASS, f"app.py has no syntax errors")
    except py_compile.PyCompileError as e:
        record(name, FAIL, str(e))

    name = "Streamlit app.py – import check (src.predict)"
    try:
        import ast
        with open(app_path, "r", encoding="utf-8") as f:
            source = f.read()
        tree = ast.parse(source)
        imports_found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports_found.append(f"from {node.module} import {[a.name for a in node.names]}")
        predict_imported = any("src.predict" in imp for imp in imports_found)
        assert predict_imported, f"app.py does not import from src.predict. Imports: {imports_found}"
        record(name, PASS, f"app.py correctly imports from src.predict")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 12: Required output specification keys
# ---------------------------------------------------------------------------
def test_required_output_keys():
    from src.predict import predict

    name = "Output Keys – all 7 required keys present"
    resume = "Python developer, 3 years experience, MCA degree. Skills: Python, SQL, ML."
    jd = "ML Engineer. Mandatory: Python, ML, SQL. 2 years. MCA required."
    try:
        res = predict(resume, jd)
        for key in REQUIRED_KEYS:
            assert key in res, f"Missing key: '{key}'"
        # Validate types
        assert isinstance(res["matching_score"], (int, float))
        assert isinstance(res["suitability"], str)
        assert isinstance(res["matched_skills"], list)
        assert isinstance(res["missing_mandatory_requirements"], list)
        assert isinstance(res["experience_assessment"], dict)
        assert isinstance(res["qualification_assessment"], dict)
        assert isinstance(res["prediction_explanation"], str)
        # Experience assessment sub-keys
        exp = res["experience_assessment"]
        for sk in ("status", "assessment"):
            assert sk in exp, f"experience_assessment missing sub-key: '{sk}'"
        # Qualification assessment sub-keys
        qual = res["qualification_assessment"]
        for sk in ("status", "assessment"):
            assert sk in qual, f"qualification_assessment missing sub-key: '{sk}'"
        record(name, PASS, f"All 7 keys present with correct types. score={res['matching_score']}")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# TEST 13: Missing info vs confirmed mismatch distinction
# ---------------------------------------------------------------------------
def test_missing_vs_mismatch_distinction():
    from src.predict import predict

    # Case A: Resume with no experience years stated → information_missing
    name = "Distinction – experience years unstated → information_missing"
    resume_a = """
    Meena Krishnan | meena@example.com
    SUMMARY: Python developer with ongoing project contributions.
    TECHNICAL SKILLS: Python, SQL, Pandas, Git
    EXPERIENCE:
    Data Analyst:
    - Processed ETL workflows and maintained SQL pipelines (duration not specified).
    EDUCATION: MCA
    """
    jd_a = "Python Data Analyst. Mandatory: Python, SQL. Minimum 1.5 years. MCA required."
    try:
        res = predict(resume_a, jd_a)
        exp = res["experience_assessment"]
        assert exp["status"] == "information_missing", \
            f"Expected 'information_missing', got '{exp['status']}'"
        assert exp["candidate_experience_years"] is None
        record(name, PASS, f"status='{exp['status']}', assessment='{exp['assessment'][:60]}'")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))

    # Case B: Resume with degree clearly stated matching requirement → confirmed_match
    name = "Distinction – matching degree → confirmed_match"
    resume_b = """
    Karthik Suresh | karthik@example.com
    SUMMARY: ML engineer with 3 years experience.
    TECHNICAL SKILLS: Python, Machine Learning, SQL, Scikit-learn
    EXPERIENCE: ML Developer (3.0 years).
    EDUCATION: MCA (Master of Computer Applications)
    """
    jd_b = "ML Engineer. Mandatory: Python, ML, SQL. 2 years. MCA required."
    try:
        res = predict(resume_b, jd_b)
        qual = res["qualification_assessment"]
        assert qual["status"] in ("confirmed_match", "confirmed_mismatch", "information_missing"), \
            f"Unexpected status: {qual['status']}"
        # MCA explicitly mentioned — should be confirmed_match
        assert qual["status"] == "confirmed_match", \
            f"Expected confirmed_match for MCA+MCA requirement, got '{qual['status']}'"
        record(name, PASS, f"status='{qual['status']}', cand_qual='{qual.get('candidate_qualification')}'")
    except Exception as e:
        record(name, FAIL, traceback.format_exc(limit=3))


# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------
def print_summary():
    total = len(results_log)
    passed = sum(1 for s, _, _ in results_log if s == PASS)
    failed = sum(1 for s, _, _ in results_log if s == FAIL)
    warned = sum(1 for s, _, _ in results_log if s == WARN)
    print("\n" + "=" * 70)
    print(f"QA AGENT SUMMARY: {passed}/{total} tests PASSED | {failed} FAILED | {warned} WARNED")
    print("=" * 70)
    if failed > 0:
        print("\nFAILED TESTS:")
        for s, name, detail in results_log:
            if s == FAIL:
                print(f"  ✗ {name}")
                if detail:
                    for line in detail.splitlines()[:5]:
                        print(f"      {line}")
    print()
    return failed == 0


if __name__ == "__main__":
    print("=" * 70)
    print("CampusPe AI/ML – QA Agent Integration Test Suite")
    print("=" * 70)
    print()

    test_model_loading()
    print()

    test_empty_inputs()
    print()

    test_whitespace_inputs()
    print()

    test_invalid_pdf()
    print()

    test_unseen_skills()
    print()

    test_unfamiliar_role()
    print()

    test_missing_qualifications()
    print()

    test_json_serialization_all_scenarios()
    print()

    test_prediction_consistency()
    print()

    test_score_range()
    print()

    test_streamlit_syntax()
    print()

    test_required_output_keys()
    print()

    test_missing_vs_mismatch_distinction()
    print()

    success = print_summary()
    sys.exit(0 if success else 1)

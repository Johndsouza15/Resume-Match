"""
app.py

CampusPe AI/ML Internship Technical Assignment
Resume–Job Suitability Prediction Web Application
Built with Streamlit and Scikit-Learn.
"""

import json
import os
import sys

# Ensure root in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd

from src.predict import predict
from src.parser import extract_text_from_pdf

st.set_page_config(
    page_title="CampusPe | Resume-Job Suitability Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for polished presentation
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .badge-suitable {
        background-color: #d4edda;
        color: #155724;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 20px;
        display: inline-block;
    }
    .badge-partial {
        background-color: #fff3cd;
        color: #856404;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 20px;
        display: inline-block;
    }
    .badge-unsuitable {
        background-color: #f8d7da;
        color: #721c24;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 20px;
        display: inline-block;
    }
    .skill-tag {
        background-color: #e3f2fd;
        color: #0d47a1;
        padding: 4px 10px;
        border-radius: 12px;
        margin: 3px;
        display: inline-block;
        font-size: 0.9em;
    }
    .missing-tag {
        background-color: #ffebee;
        color: #c62828;
        padding: 4px 10px;
        border-radius: 12px;
        margin: 3px;
        display: inline-block;
        font-size: 0.9em;
    }
</style>
""", unsafe_allow_html=True)

# Sample Presets for easy evaluator testing
PRESETS = {
    "Select a pre-filled sample...": {"resume": "", "jd": ""},
    "1. Suitable Match: ML Engineer (MCA Graduate)": {
        "resume": """John Dsouza | john.dsouza@example.com | (+91) 9876543210 | Bangalore
SUMMARY:
Dedicated and detail-oriented MCA graduate specializing in AI and Machine Learning. Practical experience in training and validating predictive models with Python, Scikit-learn, and PyTorch.

TECHNICAL SKILLS:
Python, Scikit-learn, Pandas, NumPy, SQL, Machine Learning, PyTorch, Git, Docker, REST APIs

EXPERIENCE:
Machine Learning Intern at AI Labs (1.5 years):
- Implemented data preprocessing pipelines and trained tree-based classifiers achieving 92% precision.
- Built interactive inference dashboards in Streamlit and containerized microservices using Docker.

EDUCATION:
MCA (Master of Computer Applications) - BMSIT Bangalore. Graduated with First Class Distinction.

KEY PROJECTS:
1. Candidate Suitability Evaluator: Built NLP pipeline extracting entity tokens and computing TF-IDF similarity.
2. Defect Classifier: Developed automated test scripts with Pytest and SQL database triggers.""",
        "jd": """JOB TITLE: Junior Machine Learning Engineer
DEPARTMENT: Technology & Analytics

ROLE OVERVIEW:
Seeking an ambitious ML Engineer to build, validate, and deploy predictive ML models. Responsibilities include data preprocessing, model evaluation, pipeline optimization, and cross-functional collaboration.

MANDATORY REQUIREMENTS:
- Minimum 1.0 years of demonstrable experience in machine learning or software engineering.
- Mandatory Core Competencies: Python, Machine Learning, SQL.
- Educational Qualification: Minimum MCA or B.Tech in Computer Science or related degree.

NICE TO HAVE & DESIRED SKILLS:
- Proficient in: Scikit-learn, PyTorch, Docker, Git.
- Familiarity with collaborative version control and automated unit testing."""
    },
    "2. Partially Suitable: Missing 1 Mandatory Competency (SQL)": {
        "resume": """Priya Sharma | priya.sharma@example.com | (+91) 9811223344
SUMMARY:
Python developer with 2.5 years of experience in scripting, data extraction, and web APIs.

TECHNICAL SKILLS:
Python, Django, FastAPI, REST APIs, Git, Linux, Docker, Machine Learning, Scikit-learn

EXPERIENCE:
Backend Engineer at SoftTech Solutions (2.5 years):
- Designed REST endpoints with FastAPI and processed JSON log records.
- Wrote automated test suites and managed container deployments.

EDUCATION:
B.Tech in Computer Science - State Technical University.""",
        "jd": """JOB TITLE: Data Scientist / ML Developer
MANDATORY REQUIREMENTS:
- Minimum 2.0 years experience in analytics or software engineering.
- Mandatory Core Competencies: Python, Machine Learning, SQL.
- Educational Qualification: Minimum B.Tech or MCA.

DESIRED SKILLS:
- Docker, FastAPI, Git, Pandas."""
    },
    "3. Partially Suitable: Experience Gap (Fresher for Mid-Senior Role)": {
        "resume": """Aarav Verma | aarav.verma@example.com | (+91) 9123456789
SUMMARY:
Recent graduate with strong foundational knowledge in Cloud and DevOps infrastructure.

TECHNICAL SKILLS:
Linux, Docker, Kubernetes, AWS, Terraform, CI/CD, Git, Bash, Python

EXPERIENCE:
DevOps Intern (6 months / 0.5 years):
- Configured Jenkins CI/CD pipelines and managed Docker containers on AWS EC2.

EDUCATION:
BCA (Bachelor of Computer Applications).""",
        "jd": """JOB TITLE: Senior DevOps / Platform Engineer
MANDATORY REQUIREMENTS:
- Minimum 5.0 years of demonstrable experience managing production cloud infrastructure.
- Mandatory Core Competencies: Docker, Kubernetes, Linux, AWS.
- Educational Qualification: Minimum B.Tech or MCA.

DESIRED SKILLS:
- Terraform, CI/CD, Prometheus, Grafana."""
    },
    "4. Unsuitable: Completely Unrelated Domain (Accountant applying for ML)": {
        "resume": """Ramesh Patel | ramesh.patel@example.com | (+91) 9000112233
SUMMARY:
Senior Accounting Specialist with 7 years of experience in ledger maintenance, taxation, and financial compliance.

TECHNICAL SKILLS:
Tally ERP, Bookkeeping, Financial Auditing, Taxation, MS Excel, MS Word, Billing, Accounts Payable

EXPERIENCE:
Senior Accountant at FinCorp Ltd (7.0 years):
- Managed balance sheets, GST filing, and client audit reconciliations.
- Supervised daily ledger entries and monthly payroll disbursements.

EDUCATION:
B.Com (Bachelor of Commerce) - Commerce College.""",
        "jd": """JOB TITLE: Machine Learning Engineer
MANDATORY REQUIREMENTS:
- Minimum 2.0 years of experience in machine learning and data pipelines.
- Mandatory Core Competencies: Python, Machine Learning, SQL.
- Educational Qualification: Minimum B.Tech or MCA in Computer Science.

DESIRED SKILLS:
- PyTorch, Scikit-learn, Docker, Git."""
    }
}

# SIDEBAR: Metadata & Guidelines
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.title("CampusPe Technical Evaluation")
    st.markdown("**AI/ML Internship Technical Assignment**")
    st.markdown("Candidate: **John Dsouza** (MCA Student)")
    
    st.divider()
    st.subheader("Model Architecture & Performance")
    st.markdown("""
    - **Champion Model**: Logistic Regression (Baseline with Standard Scaling)
    - **Test Macro F1**: `0.9801` (98.01%)
    - **Test Accuracy**: `97.78%` (264 / 270 correct)
    - **Cross-Validation**: 5-Fold Stratified (0.9737 +/- 0.0074)
    - **Zero Data Leakage**: Pipeline fitted strictly on train split
    """)
    
    st.divider()
    st.subheader("Matching Score Guide")
    st.markdown("""
    - **75 – 100 (Suitable)**: Complete mandatory skill coverage, adequate experience, aligned education.
    - **40 – 74 (Partially Suitable)**: Core competency overlap with minor experience gaps, 1 missing requirement, or unstated duration.
    - **0 – 39 (Unsuitable)**: Severe skill disparity, non-tech domain, or critical disqualification.
    """)
    
    st.divider()
    st.info("💡 **Explainability Note**: Missing information (e.g. unstated experience duration) is explicitly distinguished from confirmed mismatches.")

# MAIN INTERFACE
st.title("🎯 Resume–Job Suitability Predictor")
st.markdown("Evaluate candidate-job fit using machine learning, skill ontology parsing, and explainable feature attribution.")

# Preset selector
selected_preset_key = st.selectbox("⚡ Quick Load Test Scenarios (or enter your own below):", list(PRESETS.keys()))
default_resume = PRESETS[selected_preset_key]["resume"]
default_jd = PRESETS[selected_preset_key]["jd"]

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Candidate Resume Input")
    input_mode = st.radio("Select Resume Input Mode:", ["Paste Plain Text", "Upload PDF Resume"], horizontal=True)
    
    resume_input_text = ""
    if input_mode == "Upload PDF Resume":
        uploaded_pdf = st.file_uploader("Upload Resume (PDF format)", type=["pdf"])
        if uploaded_pdf is not None:
            with st.spinner("Extracting text from PDF..."):
                extracted_pdf_text = extract_text_from_pdf(uploaded_pdf)
                if extracted_pdf_text and not extracted_pdf_text.startswith("[PDF_EXTRACTION_ERROR"):
                    st.success(f"PDF parsed successfully ({len(extracted_pdf_text.split())} words extracted).")
                    resume_input_text = extracted_pdf_text
                    with st.expander("Preview Extracted PDF Text"):
                        st.text(extracted_pdf_text[:800] + ("..." if len(extracted_pdf_text) > 800 else ""))
                else:
                    st.error("Failed to parse PDF text. Please ensure it is not password protected.")
    else:
        resume_input_text = st.text_area(
            "Paste Resume Text here:",
            value=default_resume,
            height=280,
            placeholder="Paste candidate resume including Summary, Technical Skills, Experience, and Education..."
        )

with col2:
    st.subheader("📋 Job Description Input")
    jd_input_text = st.text_area(
        "Paste Job Description here:",
        value=default_jd,
        height=320,
        placeholder="Paste target job description including Mandatory Requirements, Role Overview, and Nice-to-have Skills..."
    )

evaluate_clicked = st.button("🚀 Evaluate Suitability", type="primary", use_container_width=True)

if evaluate_clicked:
    if not resume_input_text.strip() or not jd_input_text.strip():
        st.warning("⚠️ Please provide both Resume and Job Description inputs before evaluating.")
    else:
        with st.spinner("Running ML inference pipeline..."):
            results = predict(resume_input_text, jd_input_text)
            
        st.divider()
        st.subheader("📊 Prediction Results & Explainability")
        
        # Metric row
        score = results["matching_score"]
        suitability = results["suitability"]
        
        m_col1, m_col2, m_col3 = st.columns([1, 1, 2])
        
        with m_col1:
            st.metric("Matching Score", f"{score} / 100")
            st.progress(min(max(int(score), 0), 100) / 100.0)
            
        with m_col2:
            badge_class = "badge-suitable" if suitability == "Suitable" else ("badge-partial" if suitability == "Partially Suitable" else "badge-unsuitable")
            st.markdown(f"<div style='text-align: center; margin-top: 15px;'><span class='{badge_class}'>{suitability.upper()}</span></div>", unsafe_allow_html=True)
            
        with m_col3:
            st.markdown("**Executive Assessment:**")
            st.write(results["prediction_explanation"])
            
        st.divider()
        
        # Detailed Assessment Columns
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.markdown("### 🛠️ Skills Analysis")
            matched = results["matched_skills"]
            if matched:
                st.markdown(f"**Matched Competencies ({len(matched)}):**")
                tags_html = "".join([f"<span class='skill-tag'>✓ {s}</span>" for s in matched])
                st.markdown(tags_html, unsafe_allow_html=True)
            else:
                st.info("No direct skill matches detected.")
                
            missing_mand = results["missing_mandatory_requirements"]
            st.markdown("<br>", unsafe_allow_html=True)
            if missing_mand:
                st.error(f"**⚠️ Missing Mandatory Requirements ({len(missing_mand)}):**")
                missing_html = "".join([f"<span class='missing-tag'>✗ {s}</span>" for s in missing_mand])
                st.markdown(missing_html, unsafe_allow_html=True)
            else:
                st.success("✅ All mandatory technical requirements satisfied.")
                
        with res_col2:
            st.markdown("### ⏱️ Experience & Qualifications")
            
            # Experience card
            exp = results["experience_assessment"]
            exp_status = exp["status"]
            if exp_status == "information_missing":
                st.warning(f"**Experience**: {exp['assessment']}")
            elif exp_status == "confirmed_match":
                st.success(f"**Experience**: {exp['assessment']}")
            else:
                st.error(f"**Experience**: {exp['assessment']}")
                
            # Qualification card
            qual = results["qualification_assessment"]
            qual_status = qual["status"]
            if qual_status == "information_missing":
                st.warning(f"**Qualification**: {qual['assessment']}")
            elif qual_status == "confirmed_match":
                st.success(f"**Qualification**: {qual['assessment']}")
            else:
                st.error(f"**Qualification**: {qual['assessment']}")

        # JSON Output Expander
        with st.expander("🔍 View Raw JSON Response (predict() API output)"):
            st.json(results)
            st.download_button(
                "📥 Download JSON Result",
                data=json.dumps(results, indent=2),
                file_name="predict_result.json",
                mime="application/json"
            )

st.divider()
st.caption("CampusPe AI/ML Technical Assignment | Developed with Python, Scikit-learn, Streamlit, and PyPDF.")

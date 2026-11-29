"""
src/predict.py

Primary Prediction Interface for CampusPe AI/ML Internship Technical Assignment.
Provides the exact required specification function:
    predict(resume, job_description) -> dict

Returns a JSON-serializable dictionary containing:
    - matching_score: float (0.0 to 100.0)
    - suitability: "Suitable", "Partially Suitable", or "Unsuitable"
    - matched_skills: list
    - missing_mandatory_requirements: list
    - experience_assessment: dict (clearly distinguishing missing info from confirmed mismatches)
    - qualification_assessment: dict (clearly distinguishing missing info from confirmed mismatches)
    - prediction_explanation: str
"""

import json
import os
import sys
from typing import Any, Dict, Union

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np

from src.parser import (
    clean_text,
    extract_text_from_pdf,
    extract_experience_years,
    extract_candidate_experience,
    extract_job_experience_requirement,
    extract_education_level,
    assess_experience,
    assess_qualification,
    extract_accepted_qualifications,
    extract_candidate_qualifications,
    assess_qualification_alternatives
)
from src.skills_extractor import match_skills
from src.feature_engineering import ResumeJDFeaturePipeline, FEATURE_NAMES

# Paths to trained assets
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "suitability_classifier.joblib")

_CACHED_PIPELINE = None
_CACHED_MODEL = None

def load_artifacts():
    """Load serialized ML pipeline and model with caching."""
    global _CACHED_PIPELINE, _CACHED_MODEL
    if _CACHED_PIPELINE is None:
        if not os.path.exists(PIPELINE_PATH):
            raise FileNotFoundError(f"Feature pipeline not found at {PIPELINE_PATH}. Run src/train.py first.")
        _CACHED_PIPELINE = joblib.load(PIPELINE_PATH)
        
    if _CACHED_MODEL is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Classifier model not found at {MODEL_PATH}. Run src/train.py first.")
        _CACHED_MODEL = joblib.load(MODEL_PATH)
        
    return _CACHED_PIPELINE, _CACHED_MODEL

def predict(resume: Union[str, bytes, Any], job_description: str) -> Dict[str, Any]:
    """
    Evaluates candidate resume against a job description.
    
    Parameters:
        resume: Plain text string, PDF file path, or raw PDF bytes / BytesIO buffer.
        job_description: Plain text job description string.
        
    Returns:
        JSON-serializable dictionary meeting all CampusPe specification requirements.
    """
    # 1. Input parsing and normalization
    if isinstance(resume, (bytes, bytearray)) or hasattr(resume, "read"):
        resume_text = extract_text_from_pdf(resume)
    elif isinstance(resume, str) and resume.lower().endswith(".pdf") and os.path.exists(resume):
        resume_text = extract_text_from_pdf(resume)
    elif isinstance(resume, str):
        resume_text = resume
    else:
        resume_text = str(resume) if resume is not None else ""
        
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(job_description)
    
    # 2. Edge Case Handling (Empty or Whitespace-Only Inputs)
    if not resume_clean.strip() or not jd_clean.strip():
        missing_elem = "Resume" if not resume_clean.strip() else "Job Description"
        if not resume_clean.strip() and not jd_clean.strip():
            missing_elem = "Both Resume and Job Description"
        return {
            "matching_score": 0.0,
            "suitability": "Unsuitable",
            "matched_skills": [],
            "missing_mandatory_requirements": [],
            "experience_assessment": {
                "status": "information_missing",
                "candidate_experience_years": None,
                "professional_experience_years": None,
                "internship_experience_years": None,
                "required_experience_years": None,
                "delta_years": None,
                "assessment": f"{missing_elem} text is empty or unreadable."
            },
            "qualification_assessment": {
                "status": "information_missing",
                "candidate_qualification": None,
                "required_qualification": None,
                "accepted_qualifications": [],
                "matched_qualification": None,
                "assessment": f"{missing_elem} text is empty or unreadable."
            },
            "prediction_explanation": f"Evaluation halted: {missing_elem} contains no readable content. Please supply valid text or PDF content."
        }
        
    pipeline, model = load_artifacts()
    
    # 3. Domain Entity Extraction
    skill_matching = match_skills(resume_clean, jd_clean)
    matched_skills = skill_matching["matched_skills"]
    missing_mandatory = skill_matching["missing_mandatory_requirements"]
    
    candidate_exp = extract_candidate_experience(resume_clean)
    cand_exp = candidate_exp["professional_years"]
    if candidate_exp["status"] == "internship":
        cand_exp = candidate_exp["internship_years"]
    cand_exp_status = candidate_exp["status"]
    job_exp = extract_job_experience_requirement(jd_clean)
    req_exp = job_exp["minimum"]
    req_exp_status = job_exp["status"]
    exp_eval = assess_experience(
        cand_exp,
        cand_exp_status,
        req_exp,
        req_exp_status,
        req_maximum=job_exp["maximum"],
        candidate_approximate=candidate_exp["approximate"],
    )
    
    cand_degrees, cand_deg_status = extract_candidate_qualifications(resume_clean)
    accepted_degrees, accepted_deg_status = extract_accepted_qualifications(jd_clean)
    qual_eval = assess_qualification_alternatives(
        cand_degrees,
        cand_deg_status,
        accepted_degrees,
        accepted_deg_status,
    )
    
    # 4. Feature Extraction & Model Inference
    features_dict = pipeline.extract_single_pair_features(resume_clean, jd_clean)
    feat_vector = np.array([[features_dict[fname] for fname in FEATURE_NAMES]], dtype=np.float32)
    
    predicted_class = str(model.predict(feat_vector)[0])
    
    # Probabilistic Confidence
    class_order = list(model.classes_)
    probs = model.predict_proba(feat_vector)[0]
    prob_dict = {cls: float(probs[i]) for i, cls in enumerate(class_order)}
    
    p_suitable = prob_dict.get("Suitable", 0.0)
    p_partial = prob_dict.get("Partially Suitable", 0.0)
    p_unsuitable = prob_dict.get("Unsuitable", 0.0)
    
    # 5. Continuous Matching Score Formulation (0 to 100)
    # Expected probabilistic value:
    prob_score = (p_suitable * 100.0) + (p_partial * 48.0)
    
    # Feature-based heuristic check
    skill_ratio = features_dict["skill_overlap_ratio"]
    mand_ratio = features_dict["mandatory_overlap_ratio"]
    tfidf_sim = features_dict["tfidf_cosine_sim"]
    heuristic_score = (mand_ratio * 40.0) + (skill_ratio * 35.0) + (min(tfidf_sim * 2.0, 1.0) * 25.0)
    
    raw_score = 0.65 * prob_score + 0.35 * heuristic_score
    
    # Hard constraint safety caps:
    if len(missing_mandatory) > 0 and len(skill_matching["mandatory_skills"]) > 0:
        if len(missing_mandatory) == len(skill_matching["mandatory_skills"]):
            raw_score = min(raw_score, 25.0)
        else:
            raw_score = min(raw_score, 70.0)
            
    if predicted_class == "Unsuitable":
        raw_score = min(raw_score, 38.0)
    elif predicted_class == "Suitable":
        raw_score = max(raw_score, 72.0)
        
    final_matching_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
    
    # 6. Detailed Explainable Narrative
    confidence_pct = round(max(probs) * 100, 1)
    explanation_parts = [
        f"Suitability classified as '{predicted_class}' with an overall matching score of {final_matching_score}/100 "
        f"(ML model confidence: {confidence_pct}% in {predicted_class})."
    ]
    
    # Skills explanation
    if matched_skills:
        explanation_parts.append(
            f"Candidate matches {len(matched_skills)} relevant competencies: {', '.join(matched_skills[:6])}"
            f"{'...' if len(matched_skills) > 6 else ''}."
        )
    else:
        explanation_parts.append("Candidate demonstrates no direct overlap with the required skill set.")
        
    # Mandatory skills explanation
    if missing_mandatory:
        explanation_parts.append(
            f"CRITICAL GAP: Missing {len(missing_mandatory)} mandatory requirement(s): {', '.join(missing_mandatory)}."
        )
    elif skill_matching["mandatory_skills"]:
        explanation_parts.append("All identified mandatory core technical competencies are satisfied.")
        
    # Experience & qualification narrative
    explanation_parts.append(f"Experience: {exp_eval['assessment']}")
    explanation_parts.append(f"Qualification: {qual_eval['assessment']}")
    
    prediction_explanation = " ".join(explanation_parts)
    
    # 7. Construct Strictly JSON-Serializable Dictionary
    result = {
        "matching_score": final_matching_score,
        "suitability": predicted_class,
        "matched_skills": [str(s) for s in matched_skills],
        "missing_mandatory_requirements": [str(s) for s in missing_mandatory],
        "experience_assessment": {
            "status": str(exp_eval["status"]),
            "candidate_experience_years": float(exp_eval["candidate_experience_years"]) if exp_eval["candidate_experience_years"] is not None else None,
            "professional_experience_years": float(exp_eval["professional_experience_years"]) if exp_eval.get("professional_experience_years") is not None else (0.0 if exp_eval["status"] == "explicit_zero" else None),
            "internship_experience_years": float(exp_eval["internship_experience_years"]) if exp_eval.get("internship_experience_years") is not None else None,
            "required_experience_years": float(exp_eval["required_experience_years"]) if exp_eval["required_experience_years"] is not None else None,
            "required_experience_minimum": float(exp_eval["required_experience_minimum"]) if exp_eval.get("required_experience_minimum") is not None else None,
            "required_experience_maximum": float(exp_eval["required_experience_maximum"]) if exp_eval.get("required_experience_maximum") is not None else None,
            "experience_range": [float(v) for v in exp_eval["experience_range"]] if exp_eval.get("experience_range") else None,
            "is_approximate": bool(exp_eval.get("is_approximate", False)),
            "delta_years": float(exp_eval["delta_years"]) if exp_eval["delta_years"] is not None else None,
            "assessment": str(exp_eval["assessment"])
        },
        "qualification_assessment": {
            "status": str(qual_eval["status"]),
            "candidate_qualification": str(qual_eval["candidate_qualification"]) if qual_eval["candidate_qualification"] is not None else None,
            "required_qualification": str(qual_eval["required_qualification"]) if qual_eval["required_qualification"] is not None else None,
            "accepted_qualifications": [str(degree) for degree in qual_eval.get("accepted_qualifications", [])],
            "matched_qualification": str(qual_eval["matched_qualification"]) if qual_eval.get("matched_qualification") else None,
            "assessment": str(qual_eval["assessment"])
        },
        "prediction_explanation": prediction_explanation
    }
    
    # Verification of JSON serializability
    json.dumps(result)
    
    return result

if __name__ == "__main__":
    sample_resume = """
    Aarav Verma | aarav@example.com
    SUMMARY:
    Machine Learning Engineer with 2.5 years of experience in predictive analytics and NLP.
    TECHNICAL SKILLS:
    Python, Machine Learning, Scikit-learn, SQL, PyTorch, Docker, Git
    EXPERIENCE:
    ML Developer (2.5 years): Trained models and maintained backend microservices.
    EDUCATION:
    MCA (Master of Computer Applications)
    """
    
    sample_jd = """
    JOB TITLE: Machine Learning Specialist
    MANDATORY REQUIREMENTS:
    - Minimum 2.0 years experience.
    - Mandatory Core Competencies: Python, Machine Learning, SQL.
    - Educational Qualification: Minimum MCA or B.Tech.
    """
    
    res = predict(sample_resume, sample_jd)
    print(json.dumps(res, indent=2))

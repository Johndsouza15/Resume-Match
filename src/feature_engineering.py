"""
src/feature_engineering.py

Feature Engineering and Preprocessing Pipeline.
Transforms unstructured resume and job description pairs into rich numeric
feature vectors for machine learning models.
Maintains state for TF-IDF vectorizers and normalizers, preventing data leakage.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.parser import (
    clean_text,
    extract_experience_years,
    extract_candidate_experience,
    extract_job_experience_requirement,
    extract_education_level
)
from src.skills_extractor import match_skills

FEATURE_NAMES = [
    "tfidf_cosine_sim",
    "skill_overlap_ratio",
    "mandatory_overlap_ratio",
    "has_all_mandatory",
    "missing_mandatory_count",
    "cand_skill_count",
    "req_skill_count",
    "matched_skill_count",
    "experience_delta",
    "experience_missing_flag",
    "experience_ratio",
    "education_level_cand",
    "education_level_req",
    "education_delta",
    "education_missing_flag",
    "resume_word_count",
    "jd_word_count",
    "length_ratio",
    "jaccard_similarity"
]

class ResumeJDFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that converts resume and JD texts into
    engineered feature arrays.
    """
    def __init__(self, max_tfidf_features: int = 1500, ngram_range: Tuple[int, int] = (1, 2)):
        self.max_tfidf_features = max_tfidf_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_tfidf_features,
            ngram_range=self.ngram_range,
            lowercase=True
        )
        self.feature_names_ = FEATURE_NAMES
        self.is_fitted_ = False
        
    def fit(self, X: Union[pd.DataFrame, List[Tuple[str, str]]], y=None):
        """
        Fit the internal TF-IDF vectorizer on training texts only to avoid data leakage.
        """
        if isinstance(X, pd.DataFrame):
            resumes = X["resume_text"].fillna("").astype(str).tolist()
            jds = X["job_description"].fillna("").astype(str).tolist()
        elif isinstance(X, list):
            resumes = [clean_text(pair[0]) for pair in X]
            jds = [clean_text(pair[1]) for pair in X]
        else:
            raise ValueError(f"Unsupported input type for fit: {type(X)}")
            
        combined_corpus = resumes + jds
        self.tfidf_vectorizer.fit(combined_corpus)
        self.is_fitted_ = True
        return self
        
    def transform(self, X: Union[pd.DataFrame, List[Tuple[str, str]]]) -> np.ndarray:
        """
        Transform pairs into feature matrix.
        """
        if not self.is_fitted_:
            raise RuntimeError("Feature pipeline must be fitted before calling transform.")
            
        if isinstance(X, pd.DataFrame):
            pairs = list(zip(X["resume_text"], X["job_description"]))
        elif isinstance(X, list):
            pairs = X
        else:
            raise ValueError(f"Unsupported input type for transform: {type(X)}")
            
        features_list = []
        for resume_text, jd_text in pairs:
            feat_dict = self.extract_single_pair_features(resume_text, jd_text)
            features_list.append([feat_dict[fname] for fname in self.feature_names_])
            
        return np.array(features_list, dtype=np.float32)
        
    def extract_single_pair_features(self, resume_text: str, jd_text: str) -> Dict[str, Any]:
        """
        Extract detailed engineered features from a single pair.
        """
        resume_clean = clean_text(resume_text)
        jd_clean = clean_text(jd_text)
        
        # 1. TF-IDF Cosine Similarity
        if self.is_fitted_ and resume_clean and jd_clean:
            res_vec = self.tfidf_vectorizer.transform([resume_clean])
            jd_vec = self.tfidf_vectorizer.transform([jd_clean])
            sim = float(cosine_similarity(res_vec, jd_vec)[0][0])
        else:
            sim = 0.0
            
        # 2. Skill matching
        skill_res = match_skills(resume_clean, jd_clean)
        skill_overlap_ratio = skill_res["skill_overlap_ratio"]
        mandatory_overlap_ratio = skill_res["mandatory_overlap_ratio"]
        missing_mandatory_count = len(skill_res["missing_mandatory_requirements"])
        has_all_mandatory = 1.0 if missing_mandatory_count == 0 else 0.0
        cand_skill_count = len(skill_res["candidate_skills"])
        req_skill_count = len(skill_res["required_skills"])
        matched_skill_count = len(skill_res["matched_skills"])
        
        # 3. Experience assessment
        candidate_exp = extract_candidate_experience(resume_clean)
        c_exp = candidate_exp["professional_years"]
        c_status = candidate_exp["status"]
        if c_status == "internship":
            c_exp = 0.0

        jd_exp = extract_job_experience_requirement(jd_clean)
        r_exp = jd_exp["minimum"]
        r_status = jd_exp["status"]
        
        if c_status == "missing":
            exp_missing_flag = 1.0
            exp_delta = 0.0
            exp_ratio = 1.0  # neutral imputation
        else:
            exp_missing_flag = 0.0
            req_ref = r_exp if r_exp is not None else 1.0
            exp_delta = float(c_exp - req_ref)
            exp_ratio = float(min(c_exp / max(req_ref, 0.5), 2.5))
            
        # 4. Education assessment
        c_deg, c_rank, c_deg_status = extract_education_level(resume_clean)
        r_deg, r_rank, r_deg_status = extract_education_level(jd_clean)
        
        if c_deg_status == "missing":
            edu_missing_flag = 1.0
            edu_delta = 0.0
        else:
            edu_missing_flag = 0.0
            edu_delta = float(c_rank - (r_rank if r_rank > 0 else 3))
            
        # 5. Length & lexical ratios
        res_words = resume_clean.split()
        jd_words = jd_clean.split()
        res_len = len(res_words)
        jd_len = len(jd_words)
        length_ratio = res_len / max(jd_len, 1)
        
        # Jaccard similarity of unique words
        set_res = set(w.lower() for w in res_words if len(w) > 2)
        set_jd = set(w.lower() for w in jd_words if len(w) > 2)
        union_len = len(set_res.union(set_jd))
        jaccard = len(set_res.intersection(set_jd)) / max(union_len, 1)
        
        return {
            "tfidf_cosine_sim": round(sim, 4),
            "skill_overlap_ratio": skill_overlap_ratio,
            "mandatory_overlap_ratio": mandatory_overlap_ratio,
            "has_all_mandatory": has_all_mandatory,
            "missing_mandatory_count": float(missing_mandatory_count),
            "cand_skill_count": float(cand_skill_count),
            "req_skill_count": float(req_skill_count),
            "matched_skill_count": float(matched_skill_count),
            "experience_delta": round(exp_delta, 2),
            "experience_missing_flag": exp_missing_flag,
            "experience_ratio": round(exp_ratio, 2),
            "education_level_cand": float(c_rank),
            "education_level_req": float(r_rank),
            "education_delta": float(edu_delta),
            "education_missing_flag": edu_missing_flag,
            "resume_word_count": float(res_len),
            "jd_word_count": float(jd_len),
            "length_ratio": round(length_ratio, 3),
            "jaccard_similarity": round(jaccard, 4)
        }

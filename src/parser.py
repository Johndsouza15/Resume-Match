"""
src/parser.py

Text and Document Parsing Module.
Handles PDF extraction, text normalization, and regex-based extraction of
candidate experience, required experience, and educational qualifications.
Explicitly distinguishes missing information from confirmed disqualifications.
"""

import io
import re
from typing import Any, Dict, Optional, Tuple
import pypdf

# Educational hierarchy mapping
EDUCATION_HIERARCHY = {
    "phd": 6,
    "doctorate": 6,
    "m.tech": 5,
    "mtech": 5,
    "m.e": 5,
    "mca": 5,
    "m.sc": 5,
    "msc": 5,
    "mba": 5,
    "master": 5,
    "masters": 5,
    "post graduate": 5,
    "b.tech": 4,
    "btech": 4,
    "b.e": 4,
    "bachelor of engineering": 4,
    "bachelor of technology": 4,
    "b.sc": 3,
    "bsc": 3,
    "bca": 3,
    "b.com": 3,
    "bcom": 3,
    "bba": 3,
    "bachelor": 3,
    "diploma": 2,
    "high school": 1,
    "secondary": 1,
    "12th": 1,
    "10th": 1
}

def extract_text_from_pdf(pdf_source: Any) -> str:
    """
    Extract raw text from a PDF file path or file-like object (bytes / BytesIO / UploadedFile).
    """
    try:
        if isinstance(pdf_source, (str, bytes, io.BytesIO)):
            if isinstance(pdf_source, bytes):
                pdf_source = io.BytesIO(pdf_source)
            reader = pypdf.PdfReader(pdf_source)
        elif hasattr(pdf_source, "read"):
            reader = pypdf.PdfReader(pdf_source)
        else:
            raise ValueError(f"Unsupported PDF input type: {type(pdf_source)}")
            
        text_parts = []
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
                
        extracted = "\n".join(text_parts).strip()
        return extracted if extracted else ""
    except Exception as e:
        return f"[PDF_EXTRACTION_ERROR: {str(e)}]"

def clean_text(text: str) -> str:
    """Normalize text whitespace and characters."""
    if not text or not isinstance(text, str):
        return ""
    # Replace non-breaking spaces and tabs
    cleaned = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Condense multiple whitespaces
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n\n", cleaned)
    return cleaned.strip()

def extract_experience_years(text: str) -> Tuple[Optional[float], str]:
    """
    Extract years of experience from text.
    Returns: (experience_in_years, status)
    status is one of:
      - 'detected': explicit years of experience found
      - 'missing': no explicit experience stated in text
    """
    if not text:
        return None, "missing"
        
    lower = text.lower()
    
    # Explicit zero-experience statements must take precedence over duration parsing.
    if re.search(
        r"\b(?:fresher|fresh graduate|freshers)\b"
        r"|\bno (?:professional |work |industry )?(?:experience|work experience)\b"
        r"|\b(?:0|zero)\s*(?:years?|yrs?)\s*(?:of\s*)?(?:professional\s+|work\s+|industry\s+)?experience\b",
        lower,
    ):
        return 0.0, "explicit_zero"

    # Find full-time/work experience without treating education or coursework as work.
    patterns = [
        r"(?:total\s+)?(?:experience|work\s+history)?\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s*(?:of\s*)?experience)?",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of\s+relevant\s+experience)?",
        r"experience\s*:\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(?:worked|working)\s+(?:as\s+)?(?:[^.\n]{0,50}\s+)?for\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(?:worked|working)\s+[^.\n]{0,80}?\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
    ]
    
    # Check range first (e.g. 3 to 5 years)
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", lower)
    if range_match:
        val1 = float(range_match.group(1))
        val2 = float(range_match.group(2))
        return (val1 + val2) / 2.0, "detected"
        
    for pat in patterns:
        m = re.search(pat, lower)
        if m:
            try:
                val = float(m.group(1))
                if 0.0 <= val <= 40.0:  # Sensible sanity bounds
                    return val, "detected"
            except (ValueError, IndexError):
                continue
                
    # Internship duration is distinct from professional work experience.
    internship_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:-|to\s+)?\s*months?\b[^\n]{0,80}\binternship\b",
        lower,
    )
    if not internship_match:
        internship_match = re.search(
        r"(?:completed\s+(?:a\s+)?)?"
        r"(\d+(?:\.\d+)?)\s*(?:-|to\s+)?\s*(months?|month)\b"
        r"(?:\s+long)?\s+(?:software|technical|engineering|paid|summer|work)?\s*internship",
        lower,
        )
    if not internship_match:
        internship_match = re.search(
            r"\binternship\b[^\n]{0,60}?(\d+(?:\.\d+)?)\s*(months?|month)\b",
            lower,
        )
    if internship_match:
        months = float(internship_match.group(1))
        if 0 < months <= 24:
            return round(months / 12.0, 2), "internship"

    # Student/fresher/entry-level wording alone does not imply a duration.
    if re.search(r"\b(student|entry[\s\-]level|recent graduate)\b", lower):
        return None, "missing"
        
    return None, "missing"

def extract_education_level(text: str) -> Tuple[Optional[str], int, str]:
    """
    Detect candidate or required education degree.
    Returns: (degree_name, degree_rank, status)
    status is 'detected' or 'missing'.
    """
    if not text:
        return None, 0, "missing"
        
    lower = text.lower()
    best_deg = None
    best_rank = 0
    
    for degree_key, rank in sorted(EDUCATION_HIERARCHY.items(), key=lambda x: x[1], reverse=True):
        # Look for word boundary matching
        pattern = r"\b" + re.escape(degree_key) + r"\b"
        if re.search(pattern, lower):
            if rank > best_rank:
                best_rank = rank
                best_deg = degree_key.upper()
                
    if best_rank > 0:
        return best_deg, best_rank, "detected"
        
    return None, 0, "missing"


QUALIFICATION_ALIASES = {
    "b.e": ("BE", 4),
    "be": ("BE", 4),
    "bachelor of engineering": ("BE", 4),
    "b.tech": ("B.TECH", 4),
    "btech": ("B.TECH", 4),
    "bachelor of technology": ("B.TECH", 4),
    "m.e": ("ME", 5),
    "me": ("ME", 5),
    "master of engineering": ("ME", 5),
    "m.tech": ("M.TECH", 5),
    "mtech": ("M.TECH", 5),
    "master of technology": ("M.TECH", 5),
    "mca": ("MCA", 5),
    "master of computer applications": ("MCA", 5),
    "bca": ("BCA", 3),
    "bachelor of computer applications": ("BCA", 3),
    "b.sc": ("B.SC", 3),
    "bsc": ("B.SC", 3),
    "bachelor of science": ("B.SC", 3),
    "m.sc": ("M.SC", 5),
    "msc": ("M.SC", 5),
    "master of science": ("M.SC", 5),
    "mba": ("MBA", 5),
    "master of business administration": ("MBA", 5),
    "phd": ("PHD", 6),
    "ph.d": ("PHD", 6),
    "doctorate": ("PHD", 6),
    "diploma": ("DIPLOMA", 2),
}


def normalize_qualification(value: str) -> Optional[Tuple[str, int]]:
    if not value:
        return None
    key = re.sub(r"\s+", " ", value.lower().strip())
    key = key.rstrip(".")
    if key in QUALIFICATION_ALIASES:
        return QUALIFICATION_ALIASES[key]
    return None


def extract_accepted_qualifications(text: str) -> Tuple[list, str]:
    """Extract explicit degree alternatives from a job description."""
    if not text:
        return [], "missing"

    lower = text.lower()
    found = []
    matches = []
    for alias, (canonical, rank) in QUALIFICATION_ALIASES.items():
        escaped = re.escape(alias)
        match = re.search(r"\b" + escaped + r"\b", lower)
        if match:
            matches.append((match.start(), canonical))

    for _, canonical in sorted(matches, key=lambda item: item[0]):
        if canonical not in found:
            found.append(canonical)

    # Qualifying context is required: a standalone degree mentioned only in
    # an example or prose must not become an invented requirement.
    qualification_context = re.search(
        r"\b(?:qualification|degree|education|educational|eligible|eligibility|minimum|required|requires?|candidates?)\b",
        lower,
    )
    if found and qualification_context:
        return found, "detected"
    return [], "missing"


def extract_candidate_qualifications(text: str) -> Tuple[list, str]:
    """Extract degrees explicitly held by the candidate."""
    if not text:
        return [], "missing"

    lower = text.lower()
    found = []
    for alias, (canonical, rank) in QUALIFICATION_ALIASES.items():
        if re.search(r"\b" + re.escape(alias) + r"\b", lower):
            if canonical not in found:
                found.append(canonical)

    return (found, "detected") if found else ([], "missing")

def assess_experience(cand_exp: Optional[float], cand_status: str, req_exp: Optional[float], req_status: str) -> Dict[str, Any]:
    """
    Evaluate candidate experience relative to required experience,
    clearly separating missing information from confirmed mismatches.
    """
    if cand_status == "missing":
        return {
            "status": "information_missing",
            "candidate_experience_years": None,
            "required_experience_years": req_exp,
            "delta_years": None,
            "assessment": "Candidate experience duration is not explicitly specified in the resume. This represents missing information rather than a confirmed disqualification."
        }

    if cand_status == "explicit_zero":
        cand_exp = 0.0

    if cand_status == "internship":
        cand_exp = cand_exp if cand_exp is not None else 0.0

    if req_status == "missing" or req_exp is None:
        return {
            "status": (
                "internship_detected"
                if cand_status == "internship"
                else "explicit_zero"
                if cand_status == "explicit_zero"
                else "no_explicit_requirement"
            ),
            "candidate_experience_years": cand_exp,
            "professional_experience_years": 0.0 if cand_status in ("explicit_zero", "internship") else None,
            "internship_experience_years": cand_exp if cand_status == "internship" else None,
            "required_experience_years": None,
            "delta_years": None,
            "assessment": (
                f"Candidate has {cand_exp:.2f} years of internship experience. "
                "Job description specifies no explicit minimum experience."
                if cand_status == "internship"
                else (
                    "Candidate explicitly has no professional work experience. "
                    "Job description specifies no explicit minimum experience."
                    if cand_status == "explicit_zero"
                    else f"Candidate possesses approximately {cand_exp:.1f} years of experience. Job description specifies no explicit minimum duration."
                )
            )
        }
        
    delta = cand_exp - req_exp
    if cand_status == "internship":
        status = "internship_detected"
        assessment_text = (
            f"Candidate internship duration is {cand_exp:.2f} years "
            f"({cand_exp * 12:.0f} months), separate from professional work experience. "
            f"Required work experience is {req_exp:.1f} years."
        )
        return {
            "status": status,
            "candidate_experience_years": cand_exp,
            "professional_experience_years": 0.0,
            "internship_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "delta_years": round(delta, 2),
            "assessment": assessment_text
        }
    if cand_status == "explicit_zero":
        if req_exp <= 0:
            return {
                "status": "explicit_zero",
                "candidate_experience_years": 0.0,
                "professional_experience_years": 0.0,
                "required_experience_years": req_exp,
                "delta_years": 0.0,
                "assessment": "Candidate explicitly has no professional work experience and meets the stated zero-experience requirement."
            }
        return {
            "status": "explicit_zero",
            "candidate_experience_years": 0.0,
            "professional_experience_years": 0.0,
            "required_experience_years": req_exp,
            "delta_years": round(delta, 1),
            "assessment": f"Candidate explicitly has no professional work experience, while the job requires {req_exp:.1f} years."
        }
    if delta >= 0:
        assessment_text = f"Candidate meets or exceeds requirement with {cand_exp:.1f} years vs {req_exp:.1f} years required (+{delta:.1f} yrs)."
        verdict = "confirmed_match"
    elif delta >= -1.0:
        assessment_text = f"Candidate slightly below requirement with {cand_exp:.1f} years vs {req_exp:.1f} years required ({delta:.1f} yrs gap, potentially acceptable for junior roles)."
        verdict = "minor_gap"
    else:
        assessment_text = f"Candidate has a notable experience gap with {cand_exp:.1f} years vs {req_exp:.1f} years required ({delta:.1f} yrs gap)."
        verdict = "confirmed_mismatch"
        
    return {
        "status": verdict,
        "candidate_experience_years": cand_exp,
        "required_experience_years": req_exp,
        "delta_years": round(delta, 1),
        "assessment": assessment_text
    }

def assess_qualification(cand_deg: Optional[str], cand_rank: int, cand_status: str, req_deg: Optional[str], req_rank: int, req_status: str) -> Dict[str, Any]:
    """
    Evaluate educational qualifications, clearly separating missing info from mismatches.
    """
    if cand_status == "missing":
        return {
            "status": "information_missing",
            "candidate_qualification": None,
            "required_qualification": req_deg,
            "assessment": "Candidate educational degree is not explicitly specified in the resume. Treated as missing information rather than an outright rejection."
        }
        
    if req_status == "missing" or req_rank == 0:
        return {
            "status": "no_explicit_requirement",
            "candidate_qualification": cand_deg,
            "required_qualification": None,
            "assessment": f"Candidate holds {cand_deg}. No specific mandatory degree requirement enforced in job description."
        }
        
    delta_rank = cand_rank - req_rank
    if delta_rank >= 0:
        verdict = "confirmed_match"
        assessment_text = f"Candidate qualification ({cand_deg}) meets or exceeds required level ({req_deg})."
    else:
        verdict = "confirmed_mismatch"
        assessment_text = f"Candidate qualification ({cand_deg}) is below the preferred minimum degree ({req_deg})."
        
    return {
        "status": verdict,
        "candidate_qualification": cand_deg,
        "required_qualification": req_deg,
        "rank_delta": delta_rank,
        "assessment": assessment_text
    }


def assess_qualification_alternatives(
    candidate_qualifications: list,
    candidate_status: str,
    accepted_qualifications: list,
    accepted_status: str,
) -> Dict[str, Any]:
    """Match candidate degrees against explicitly accepted JD alternatives."""
    if candidate_status == "missing":
        return {
            "status": "information_missing",
            "candidate_qualification": None,
            "accepted_qualifications": accepted_qualifications,
            "required_qualification": ", ".join(accepted_qualifications) if accepted_qualifications else None,
            "assessment": "Candidate educational degree is not explicitly specified in the resume. Treated as missing information rather than an outright rejection.",
        }

    candidate_label = ", ".join(candidate_qualifications)
    if accepted_status == "missing" or not accepted_qualifications:
        return {
            "status": "no_explicit_requirement",
            "candidate_qualification": candidate_label,
            "accepted_qualifications": [],
            "required_qualification": None,
            "assessment": f"Candidate holds {candidate_label}. The job description does not clearly specify an accepted degree requirement.",
        }

    matched = [degree for degree in candidate_qualifications if degree in accepted_qualifications]
    accepted_label = ", ".join(accepted_qualifications)
    if matched:
        match_label = ", ".join(matched)
        return {
            "status": "confirmed_match",
            "candidate_qualification": candidate_label,
            "accepted_qualifications": accepted_qualifications,
            "required_qualification": accepted_label,
            "matched_qualification": match_label,
            "assessment": f"Candidate holds {match_label}, which is explicitly listed as an accepted qualification: {accepted_label}.",
        }

    return {
        "status": "confirmed_mismatch",
        "candidate_qualification": candidate_label,
        "accepted_qualifications": accepted_qualifications,
        "required_qualification": accepted_label,
        "assessment": f"Candidate holds {candidate_label}, not any of the explicitly accepted qualifications: {accepted_label}.",
    }

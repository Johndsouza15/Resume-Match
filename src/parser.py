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
    
    # Common regex patterns for experience
    patterns = [
        # e.g., "5.5 years of experience", "3+ yrs", "4 years", "1-2 years"
        r"(?:total\s+)?(?:experience|work\s+history)?\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s*(?:of\s*)?experience)?",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of\s+relevant\s+experience)?",
        r"experience\s*:\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"minimum\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)"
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
                
    # Check if words like "intern", "fresher", "student", "entry level" are explicitly present
    if re.search(r"\b(fresher|entry[\s\-]level|internship|student|recent graduate)\b", lower):
        return 0.5, "detected"
        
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
        
    if req_status == "missing" or req_exp is None:
        return {
            "status": "no_explicit_requirement",
            "candidate_experience_years": cand_exp,
            "required_experience_years": None,
            "delta_years": None,
            "assessment": f"Candidate possesses approximately {cand_exp:.1f} years of experience. Job description specifies no explicit minimum duration."
        }
        
    delta = cand_exp - req_exp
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

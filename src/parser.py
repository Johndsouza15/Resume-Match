"""
src/parser.py

Text and Document Parsing Module.
Handles PDF extraction, text normalization, and regex-based extraction of
candidate experience, required experience, and educational qualifications.
Explicitly distinguishes missing information from confirmed disqualifications.
"""

import io
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple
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

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

EMPLOYMENT_HEADINGS = (
    "professional experience", "work experience", "employment history",
    "employment", "experience",
)
INTERNSHIP_HEADINGS = ("internship experience", "internships", "internship")
NON_EMPLOYMENT_HEADINGS = (
    "education", "academic", "projects", "project", "certifications",
    "certification", "volunteering", "volunteer", "courses", "coursework",
)


def _parse_partial_date(token: str, end_of_period: bool = False) -> Optional[Tuple[date, bool]]:
    value = token.strip().lower().rstrip(".,")
    if re.search(r"\b(present|current|till\s+date|till now|to date)\b", value):
        return None, True

    numeric = re.match(r"^(\d{1,2})\s*[/-]\s*(\d{4})$", value)
    if numeric:
        month, year = int(numeric.group(1)), int(numeric.group(2))
        if 1 <= month <= 12:
            day = 28 if end_of_period and month == 2 else 31 if end_of_period and month in (1, 3, 5, 7, 8, 10, 12) else 30
            if month == 2:
                day = 28
                if year % 400 == 0 or (year % 4 == 0 and year % 100 != 0):
                    day = 29
            if end_of_period:
                return date(year, month, day), True
            return date(year, month, 1), True

    year_only = re.match(r"^(\d{4})$", value)
    if year_only:
        year = int(year_only.group(1))
        if 1900 <= year <= 2100:
            return (date(year, 12, 31) if end_of_period else date(year, 1, 1), True)

    month_year = re.match(
        r"^([a-z]{3,9})\s*[,\s]\s*(\d{4})$",
        value,
    )
    if month_year:
        month = MONTHS.get(month_year.group(1))
        year = int(month_year.group(2))
        if month and 1900 <= year <= 2100:
            if end_of_period:
                if month == 2:
                    day = 29 if year % 400 == 0 or (year % 4 == 0 and year % 100 != 0) else 28
                elif month in (4, 6, 9, 11):
                    day = 30
                else:
                    day = 31
            else:
                day = 1
            return date(year, month, day), True
    return None, False


def _merge_intervals(intervals: List[Tuple[date, date]]) -> List[Tuple[date, date]]:
    if not intervals:
        return []
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def calculate_experience_duration(
    intervals: List[Tuple[date, date]],
    as_of: Optional[date] = None,
) -> Tuple[float, bool]:
    """Calculate merged inclusive employment duration in decimal years."""
    today = as_of or date.today()
    normalized = []
    ongoing = False
    for start, end in intervals:
        if end > today:
            end = today
            ongoing = True
        if end >= start:
            normalized.append((start, end))
    merged = _merge_intervals(normalized)
    months = 0
    for start, end in merged:
        months += (end.year - start.year) * 12 + end.month - start.month + 1
    months = max(0, months)
    years = round(months / 12.0, 2)
    return years, ongoing


def extract_employment_date_ranges(
    text: str,
    as_of: Optional[date] = None,
) -> Dict[str, Any]:
    """Extract unambiguous employment or internship ranges from resume section context."""
    if not text:
        return {"professional": [], "internship": [], "approximate": False}

    professional_intervals: List[Tuple[date, date]] = []
    internship_intervals: List[Tuple[date, date]] = []
    approximate = False
    section = "unknown"

    month_name = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    date_token = (
        rf"(?:{month_name}\s*,?\s*\d{{4}}|\d{{1,2}}[/-]\d{{4}}|\d{{4}}|"
        r"present|current|till\s+date)"
    )
    range_pattern = re.compile(
        rf"\b({date_token})\s*(?:[-–—]|to)\s*({date_token})\b",
        re.I,
    )

    for raw_line in clean_text(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if heading in EMPLOYMENT_HEADINGS:
            section = "professional"
            continue
        if heading in INTERNSHIP_HEADINGS:
            section = "internship"
            continue
        if heading in NON_EMPLOYMENT_HEADINGS:
            section = "non_employment"
            continue

        if section == "non_employment":
            continue

        for match in range_pattern.finditer(line):
            start_token, end_token = match.group(1), match.group(2)
            start_result = _parse_partial_date(start_token, end_of_period=False)
            ongoing = bool(re.search(r"\b(present|current|till\s+date)\b", end_token, re.I))
            if ongoing:
                end_result = (as_of or date.today(), True)
            else:
                end_result = _parse_partial_date(end_token, end_of_period=True)

            if not start_result[1] or not end_result:
                continue
            start = start_result[0]
            end = end_result[0]
            if end is None or end < start:
                continue

            context = f"{section} {line}".lower()
            if section == "internship" or re.search(r"\bintern(ship|ed|ing)?\b", context):
                internship_intervals.append((start, end))
                if ongoing:
                    approximate = True
            elif section == "professional" or re.search(
                r"\b(?:employed|employment|worked|working|developer|engineer|analyst|manager|consultant|associate|at\s+[A-Z]|\bcompany\b)\b",
                context,
                re.I,
            ):
                professional_intervals.append((start, end))
                if ongoing:
                    approximate = True
            else:
                continue

    professional_duration, ongoing_professional = calculate_experience_duration(
        professional_intervals, as_of
    )
    internship_duration, ongoing_internship = calculate_experience_duration(
        internship_intervals, as_of
    )
    approximate = approximate or ongoing_professional or ongoing_internship
    return {
        "professional": professional_intervals,
        "internship": internship_intervals,
        "professional_years": professional_duration if professional_intervals else None,
        "internship_years": internship_duration if internship_intervals else None,
        "approximate": approximate,
    }


def extract_candidate_experience(
    text: str,
    as_of: Optional[date] = None,
) -> Dict[str, Any]:
    """Extract candidate professional and internship experience conservatively."""
    if not text:
        return {
            "professional_years": None, "internship_years": None, "status": "missing",
            "approximate": False, "assessment": "Resume text is missing.",
        }

    lower = text.lower()
    if re.search(
        r"\bfresher\b.{0,50}\b(?:no|zero)\s+(?:professional\s+|work\s+|industry\s+)?(?:experience|work experience)\b"
        r"|\b(?:no|zero)\s+(?:professional\s+|work\s+|industry\s+)?(?:experience|work experience)\b"
        r"|\b(?:0|zero)\s*(?:years?|yrs?)\s*(?:of\s*)?(?:professional\s+|work\s+)?experience\b",
        lower,
        re.I | re.S,
    ):
        return {
            "professional_years": 0.0, "internship_years": None, "status": "explicit_zero",
            "approximate": False, "assessment": "Candidate explicitly states no professional work experience.",
        }

    internship_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*-?\s*(?:months?|month)\b[^\n]{0,100}\binternship\b"
        r"|\binternship\b[^\n]{0,100}?\b(\d+(?:\.\d+)?)\s*-?\s*(?:months?|month)\b",
        lower,
    )
    internship_years = None
    if internship_match:
        raw_months = next((g for g in internship_match.groups() if g and g.replace(".", "", 1).isdigit()), None)
        if raw_months:
            months = float(raw_months)
            if 0 < months <= 24:
                internship_years = round(months / 12.0, 2)

    if internship_years is not None:
        # An internship is shown separately and never substituted for professional experience.
        return {
            "professional_years": 0.0, "internship_years": internship_years,
            "status": "internship", "approximate": False,
            "assessment": f"Candidate has {internship_years:.2f} years of internship experience.",
        }

    range_match = re.search(
        r"\b(?:total\s+)?(?:experience|work\s+experience|professional\s+experience)\s*[:\-]?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        lower,
    )
    if not range_match:
        range_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b"
            r"[^\n]{0,45}\b(?:of\s+)?(?:professional\s+|industry\s+|work\s+|relevant\s+)?experience\b",
            lower,
        )
    if not range_match:
        range_match = re.search(
            r"\b(?:worked|working)\b[^\n]{0,100}?\bfor\s+(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
            lower,
        )
    if range_match:
        value = float(range_match.group(1))
        if 0 <= value <= 40:
            return {
                "professional_years": value, "internship_years": None, "status": "detected",
                "approximate": False, "assessment": f"Candidate explicitly states {value:g} years of professional experience.",
            }

    date_info = extract_employment_date_ranges(text, as_of)
    if date_info["professional_years"] is not None:
        return {
            "professional_years": date_info["professional_years"],
            "internship_years": date_info["internship_years"],
            "status": "detected",
            "approximate": date_info["approximate"],
            "assessment": (
                "Candidate employment duration is approximately "
                f"{date_info['professional_years']:g} years based on merged employment date ranges."
                if date_info["approximate"]
                else f"Candidate employment duration is {date_info['professional_years']:g} years based on employment date ranges."
            ),
        }
    if date_info["internship_years"] is not None:
        return {
            "professional_years": 0.0,
            "internship_years": date_info["internship_years"],
            "status": "internship",
            "approximate": date_info["approximate"],
            "assessment": f"Candidate has {date_info['internship_years']:g} years of internship experience.",
        }

    return {
        "professional_years": None, "internship_years": None, "status": "missing",
        "approximate": False,
        "assessment": "Employment duration could not be reliably determined from the supplied resume. "
                       "Candidate experience duration is not explicitly specified. "
                       "This does not automatically mean the candidate has no experience.",
    }


def extract_experience_years(text: str) -> Tuple[Optional[float], str]:
    """Compatibility wrapper; resume extraction uses candidate-specific rules."""
    candidate = extract_candidate_experience(text)
    if candidate["status"] == "explicit_zero":
        return 0.0, "explicit_zero"
    if candidate["status"] == "internship":
        return candidate["internship_years"], "internship"
    return candidate["professional_years"], candidate["status"]


def extract_job_experience_requirement(text: str) -> Dict[str, Any]:
    """Extract mandatory, range, preferred, or absent experience requirements from a JD."""
    if not text:
        return {"status": "missing", "minimum": None, "maximum": None, "preferred": False,
                "assessment": "Job description experience requirement is missing."}
    lower = text.lower()

    no_requirement = re.search(
        r"\b(?:freshers?\s+(?:are\s+)?welcome|no\s+(?:prior\s+)?(?:experience|work experience)\s+(?:is\s+)?required|"
        r"no\s+(?:prior\s+)?experience\s+needed|entry[\s-]level\b|fresher(?:s)?\b)",
        lower,
    )
    preferred = re.search(
        r"\bexperience\s+(?:is\s+)?(?:preferred|desired)\s*(?:but\s+)?(?:not\s+mandatory|not\s+required)?\b"
        r"|\b(?:preferred|desired)\s+experience\b",
        lower,
    )
    if no_requirement:
        return {"status": "no_requirement", "minimum": 0.0, "maximum": None,
                "preferred": False, "assessment": "Job description does not require prior experience."}
    if preferred:
        return {"status": "preferred", "minimum": None, "maximum": None,
                "preferred": True, "assessment": "Experience is preferred but not mandatory."}

    range_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(?:-|–|—|\s+to\s+)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)"
        r"[^\n]{0,60}\b(?:experience|exp\.?)\b",
        lower,
    )
    if not range_match:
        range_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:-|–|—|\s+to\s+)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)"
            r"\b(?:\s+of)?\s+(?:relevant\s+|professional\s+|work\s+)?experience\b",
            lower,
        )
    if range_match:
        minimum = float(range_match.group(1))
        maximum = float(range_match.group(2))
        if 0 <= minimum <= maximum <= 40:
            return {"status": "range", "minimum": minimum, "maximum": maximum,
                    "preferred": False,
                    "assessment": f"Job description specifies a {minimum:g}-{maximum:g} year experience range."}

    minimum_match = re.search(
        r"\b(?:minimum|min\.?|at\s+least|at\s+minimum)\s*:?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"
        r"[^\n]{0,50}\b(?:experience|exp\.?)\b",
        lower,
    )
    if not minimum_match:
        minimum_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)\b"
            r"[^\n]{0,50}\b(?:of\s+)?(?:relevant\s+|professional\s+|work\s+|industry\s+|python\s+)?(?:experience|development)\b",
            lower,
        )
    if not minimum_match:
        minimum_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
            r"[^\n]{0,50}\b(?:of\s+)?(?:relevant\s+|professional\s+|work\s+|industry\s+)?experience\b",
            lower,
        )
    if minimum_match:
        minimum = float(minimum_match.group(1))
        if 0 <= minimum <= 40:
            return {"status": "detected", "minimum": minimum, "maximum": None,
                    "preferred": False,
                    "assessment": f"Job description requires at least {minimum:g} years of experience."}

    if re.search(r"\b(?:experience|work experience|professional experience)\b", lower):
        return {"status": "ambiguous", "minimum": None, "maximum": None,
                "preferred": False,
                "assessment": "Job description mentions experience, but no reliable minimum could be determined."}
    return {"status": "missing", "minimum": None, "maximum": None, "preferred": False,
            "assessment": "Job description does not specify an explicit experience requirement."}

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

def assess_experience(
    cand_exp: Optional[float],
    cand_status: str,
    req_exp: Optional[float],
    req_status: str,
    req_maximum: Optional[float] = None,
    candidate_approximate: bool = False,
) -> Dict[str, Any]:
    """Evaluate candidate experience against an explicit or absent JD requirement."""
    if cand_status == "missing":
        return {
            "status": "information_missing",
            "candidate_experience_years": None,
            "professional_experience_years": None,
            "internship_experience_years": None,
            "required_experience_years": req_exp,
            "required_experience_minimum": req_exp,
            "required_experience_maximum": req_maximum,
            "experience_range": [req_exp, req_maximum] if req_status == "range" and req_exp is not None and req_maximum is not None else None,
            "is_approximate": False,
            "delta_years": None,
            "assessment": "Employment duration could not be reliably determined from the supplied resume. "
                          "Candidate experience duration is not explicitly specified. "
                          "This does not automatically mean the candidate has no experience.",
        }

    candidate_years = 0.0 if cand_status in ("explicit_zero", "internship") else cand_exp

    if req_status in ("missing", "no_requirement") or req_exp is None:
        if cand_status == "internship":
            status = "internship_detected"
            assessment = (
                f"Candidate has {cand_exp:.2f} years of internship experience "
                "separate from professional work experience."
            )
        elif cand_status == "explicit_zero":
            status = "explicit_zero"
            assessment = "Candidate explicitly has no professional work experience. "
        else:
            status = "no_explicit_requirement"
            assessment = f"Candidate possesses approximately {cand_exp:.1f} years of experience."
        if req_status == "no_requirement":
            assessment += " The job description has no experience requirement."
        elif req_status == "missing":
            assessment += " The job description does not specify an explicit experience requirement."
        return {
            "status": status,
            "candidate_experience_years": cand_exp,
            "professional_experience_years": 0.0 if cand_status in ("explicit_zero", "internship") else cand_exp,
            "internship_experience_years": cand_exp if cand_status == "internship" else None,
            "required_experience_years": None,
            "required_experience_minimum": None,
            "required_experience_maximum": None,
            "experience_range": None,
            "is_approximate": candidate_approximate,
            "delta_years": None,
            "assessment": assessment,
        }

    if req_status == "preferred":
        return {
            "status": "internship_detected" if cand_status == "internship" else "preferred_experience",
            "candidate_experience_years": cand_exp,
            "professional_experience_years": 0.0 if cand_status in ("explicit_zero", "internship") else cand_exp,
            "internship_experience_years": cand_exp if cand_status == "internship" else None,
            "required_experience_years": None,
            "required_experience_minimum": None,
            "required_experience_maximum": None,
            "experience_range": None,
            "is_approximate": candidate_approximate,
            "delta_years": None,
            "assessment": "Experience is preferred but not mandatory.",
        }

    if req_status == "ambiguous":
        return {
            "status": "information_missing",
            "candidate_experience_years": cand_exp,
            "professional_experience_years": cand_exp if cand_status == "detected" else (0.0 if cand_status in ("explicit_zero", "internship") else None),
            "internship_experience_years": cand_exp if cand_status == "internship" else None,
            "required_experience_years": None,
            "required_experience_minimum": None,
            "required_experience_maximum": None,
            "experience_range": None,
            "is_approximate": candidate_approximate,
            "delta_years": None,
            "assessment": "The job description mentions experience, but no reliable minimum requirement could be determined.",
        }

    if cand_status == "internship":
        return {
            "status": "internship_detected",
            "candidate_experience_years": cand_exp,
            "professional_experience_years": 0.0,
            "internship_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "required_experience_minimum": req_exp,
            "required_experience_maximum": req_maximum,
            "experience_range": [req_exp, req_maximum] if req_status == "range" and req_maximum is not None else None,
            "is_approximate": candidate_approximate,
            "delta_years": None,
            "assessment": (
                f"Candidate internship duration is {cand_exp:.2f} years "
                f"({cand_exp * 12:.0f} months), separate from professional work experience."
            ),
        }

    if cand_status == "explicit_zero":
        delta = -req_exp
        status = "confirmed_match" if req_exp <= 0 else "experience_gap"
        return {
            "status": status,
            "candidate_experience_years": 0.0,
            "professional_experience_years": 0.0,
            "internship_experience_years": None,
            "required_experience_years": req_exp,
            "required_experience_minimum": req_exp,
            "required_experience_maximum": req_maximum,
            "experience_range": [req_exp, req_maximum] if req_status == "range" and req_maximum is not None else None,
            "is_approximate": False,
            "delta_years": round(delta, 2),
            "assessment": (
                "Candidate explicitly has no professional work experience and meets the zero-experience requirement."
                if req_exp <= 0
                else f"Candidate explicitly has no professional work experience; the job requires {req_exp:g} years."
            ),
        }

    comparison_requirement = req_exp
    if req_status == "range" and req_maximum is not None:
        if cand_exp >= req_exp:
            verdict = "confirmed_match"
            delta = round(cand_exp - req_exp, 2)
            assessment = f"Candidate experience is within or above the {req_exp:g}-{req_maximum:g} year range."
        else:
            delta = round(cand_exp - req_exp, 2)
            verdict = "experience_gap"
            assessment = f"Candidate has {cand_exp:g} years; the job specifies a {req_exp:g}-{req_maximum:g} year experience range."
    else:
        delta = round(cand_exp - req_exp, 2)
        if delta >= 0:
            verdict = "confirmed_match"
            assessment = f"Candidate meets or exceeds the requirement: {cand_exp:g} years versus {req_exp:g} years required."
        else:
            verdict = "experience_gap"
            assessment = f"Candidate has {cand_exp:g} years versus {req_exp:g} years required."

    return {
        "status": verdict,
        "candidate_experience_years": cand_exp,
        "professional_experience_years": cand_exp,
        "internship_experience_years": None,
        "required_experience_years": req_exp,
        "required_experience_minimum": req_exp,
        "required_experience_maximum": req_maximum,
        "experience_range": [req_exp, req_maximum] if req_status == "range" and req_maximum is not None else None,
        "is_approximate": candidate_approximate,
        "delta_years": delta if verdict == "confirmed_match" or req_status != "range" else (delta if cand_exp < req_exp else None),
        "assessment": assessment,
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

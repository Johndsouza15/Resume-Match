"""
src/skills_extractor.py

Skill Extraction and Mandatory Requirements Matching Module.
Extracts normalized technical and domain skills using an extensive multi-word
vocabulary with synonym mapping and regex boundary matching.
Extracts mandatory vs optional requirements from Job Descriptions.
"""

import re
from typing import Any, Dict, List, Set, Tuple

# Comprehensive taxonomy with aliases and standardized forms
SKILL_TAXONOMY = {
    # Programming Languages
    "python": ["python", "py", "python3"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "core java", "j2se"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", ".net"],
    "go": ["golang", "go language"],
    "rust": ["rust"],
    "sql": ["sql", "structured query language"],
    "bash": ["bash", "shell scripting", "sh"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "html/css": ["html", "html5", "css", "css3", "html/css"],
    
    # ML / AI / Data Science
    "machine learning": ["machine learning", "ml", "statistical modeling"],
    "deep learning": ["deep learning", "dl", "neural networks"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf", "keras"],
    "nlp": ["nlp", "natural language processing", "text mining", "spacy", "nltk"],
    "computer vision": ["computer vision", "cv", "opencv"],
    "mlops": ["mlops", "model deployment", "model monitoring"],
    "data analysis": ["data analysis", "exploratory data analysis", "eda"],
    
    # Backend / Web Frameworks
    "django": ["django"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "rest apis": ["rest apis", "restful api", "rest api", "web apis"],
    "microservices": ["microservices", "microservice architecture"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis", "caching"],
    "graphql": ["graphql"],
    
    # Frontend Frameworks
    "react": ["react", "react.js", "reactjs"],
    "node.js": ["node.js", "nodejs", "node"],
    "next.js": ["next.js", "nextjs"],
    "angular": ["angular", "angularjs"],
    "vue.js": ["vue", "vue.js", "vuejs"],
    "tailwind css": ["tailwind", "tailwind css", "tailwindcss"],
    "redux": ["redux", "state management"],
    
    # Cloud & DevOps
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services", "ec2", "s3"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud platform", "google cloud"],
    "ci/cd": ["ci/cd", "continuous integration", "continuous deployment"],
    "jenkins": ["jenkins"],
    "git": ["git", "github", "gitlab", "version control"],
    "linux": ["linux", "unix", "ubuntu"],
    "terraform": ["terraform", "iac", "infrastructure as code"],
    "ansible": ["ansible"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    
    # Data Engineering
    "apache spark": ["spark", "apache spark", "pyspark"],
    "airflow": ["airflow", "apache airflow"],
    "snowflake": ["snowflake"],
    "kafka": ["kafka", "apache kafka"],
    "etl": ["etl", "data pipeline", "extract transform load"],
    "data modeling": ["data modeling", "dimensional modeling", "star schema"],
    
    # Cybersecurity
    "network security": ["network security", "firewalls", "vpn"],
    "siem": ["siem", "security information"],
    "splunk": ["splunk"],
    "vulnerability assessment": ["vulnerability assessment", "vapt"],
    "penetration testing": ["penetration testing", "pen testing"],
    "wireshark": ["wireshark", "packet analysis"],
    "incident response": ["incident response", "incident handling"],
    "owasp": ["owasp", "owasp top 10"],
    "burp suite": ["burp suite"],
    
    # QA & Testing
    "selenium": ["selenium", "selenium webdriver"],
    "pytest": ["pytest"],
    "cypress": ["cypress"],
    "playwright": ["playwright"],
    "postman": ["postman", "api testing"],
    "test automation": ["test automation", "automated testing"],
    "manual testing": ["manual testing", "functional testing"],
    "jira": ["jira", "issue tracking"],
    
    # Product Management & Design
    "product roadmap": ["product roadmap", "roadmap planning"],
    "user research": ["user research", "customer discovery"],
    "agile/scrum": ["agile", "scrum", "sprint planning", "agile/scrum"],
    "a/b testing": ["a/b testing", "ab testing", "experimentation"],
    "wireframing": ["wireframing", "mockups"],
    "figma": ["figma"],
    "prd writing": ["prd", "product requirements document", "prd writing"],
    
    # General / Non-tech skills for baseline matching
    "communication": ["communication", "interpersonal skills"],
    "tally erp": ["tally", "tally erp"],
    "bookkeeping": ["bookkeeping", "accounting records"],
    "patient care": ["patient care", "nursing care"]
}

def extract_skills_from_text(text: str) -> List[str]:
    """
    Extract all matching standard skill names from the given text.
    Uses regex word boundaries to avoid false substring matches.
    """
    if not text:
        return []
        
    lower_text = text.lower()
    found_skills = set()
    
    for standard_skill, aliases in SKILL_TAXONOMY.items():
        for alias in aliases:
            # Special regex handling for characters like +, #, ., /
            escaped_alias = re.escape(alias)
            # Use negative lookbehind/lookahead for word boundaries
            pattern = rf"(?<![a-zA-Z0-9]){escaped_alias}(?![a-zA-Z0-9])"
            if re.search(pattern, lower_text):
                found_skills.add(standard_skill)
                break
                
    return sorted(list(found_skills))

def extract_mandatory_skills_from_jd(jd_text: str) -> Tuple[List[str], List[str]]:
    """
    Separate mandatory skills from general/nice-to-have skills in a Job Description.
    Returns: (mandatory_skills, all_required_skills)
    """
    if not jd_text:
        return [], []
        
    all_skills = extract_skills_from_text(jd_text)
    
    # Look for mandatory section headers
    mandatory_patterns = [
        r"(?:mandatory requirements?|must have|minimum qualifications?|core competencies?|required skills?)(.*?)(?:nice to have|preferred|desired|about the role|benefits|$)",
        r"mandatory[:\s](.*?)(?:\n\n|$)"
    ]
    
    mandatory_skills = set()
    for pat in mandatory_patterns:
        match = re.search(pat, jd_text, re.IGNORECASE | re.DOTALL)
        if match:
            section_text = match.group(1)
            extracted = extract_skills_from_text(section_text)
            mandatory_skills.update(extracted)
            
    # If no explicit section was matched, treat top skills or first 3 as mandatory
    if not mandatory_skills and all_skills:
        mandatory_skills = set(all_skills[:min(3, len(all_skills))])
        
    return sorted(list(mandatory_skills)), all_skills

def match_skills(resume_text: str, jd_text: str) -> Dict[str, Any]:
    """
    Perform deep skill matching between resume and job description.
    Distinguishes matched skills, missing mandatory skills, and missing desired skills.
    """
    cand_skills = extract_skills_from_text(resume_text)
    mandatory_skills, all_req_skills = extract_mandatory_skills_from_jd(jd_text)
    
    cand_set = set(cand_skills)
    req_set = set(all_req_skills)
    mand_set = set(mandatory_skills)
    
    matched_skills = sorted(list(cand_set.intersection(req_set)))
    missing_mandatory = sorted(list(mand_set.difference(cand_set)))
    missing_desired = sorted(list(req_set.difference(cand_set).difference(mand_set)))
    additional_cand = sorted(list(cand_set.difference(req_set)))
    
    skill_overlap_ratio = len(matched_skills) / max(len(req_set), 1)
    mandatory_overlap_ratio = (len(mand_set) - len(missing_mandatory)) / max(len(mand_set), 1) if mand_set else 1.0
    
    return {
        "candidate_skills": cand_skills,
        "required_skills": all_req_skills,
        "mandatory_skills": mandatory_skills,
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_mandatory,
        "missing_desired_skills": missing_desired,
        "additional_candidate_skills": additional_cand,
        "skill_overlap_ratio": round(skill_overlap_ratio, 3),
        "mandatory_overlap_ratio": round(mandatory_overlap_ratio, 3)
    }

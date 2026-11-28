"""
src/data_generator.py

Dataset Generation Module for CampusPe AI/ML Internship Technical Assignment.
Generates a realistic, diverse, multi-role dataset of resume and job description pairs
with ground-truth suitability labels, fine-grained skill mappings, experience assessment,
and educational qualifications.
"""

import json
import os
import random
import numpy as np
import pandas as pd

# Set reproducible seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DOMAINS = {
    "Data Science / ML": {
        "titles": ["Machine Learning Engineer", "Data Scientist", "NLP Engineer", "Computer Vision Specialist", "AI Research Intern"],
        "core_skills": ["Python", "Scikit-learn", "Pandas", "NumPy", "SQL", "Machine Learning", "Data Analysis", "Git"],
        "advanced_skills": ["PyTorch", "TensorFlow", "MLOps", "Docker", "AWS", "NLP", "Deep Learning", "Spark", "FastAPI"],
        "mandatory_options": [
            ["Python", "Machine Learning", "SQL"],
            ["Python", "PyTorch", "Deep Learning"],
            ["Python", "Scikit-learn", "Pandas"]
        ],
        "typical_degrees": ["MCA", "B.Tech in Computer Science", "M.Tech in AI", "M.Sc in Data Science", "B.E Computer Science"],
        "job_templates": [
            "We are seeking an ambitious {title} to build, validate, and deploy predictive ML models. Responsibilities include data preprocessing, model evaluation, pipeline optimization, and cross-functional team collaboration.",
            "Looking for a {title} with strong foundations in statistical modeling, NLP, and machine learning algorithms. You will design production-grade data pipelines and deploy ML microservices.",
            "Join our AI laboratory as a {title}. You will design novel deep learning architectures, conduct rigorous validation experiments, and translate research prototypes into reliable backend services."
        ]
    },
    "Full Stack / Backend": {
        "titles": ["Backend Developer", "Full Stack Engineer", "Python Backend Developer", "Java Software Engineer", "Web Developer"],
        "core_skills": ["Python", "JavaScript", "SQL", "Git", "REST APIs", "PostgreSQL", "HTML/CSS", "Linux"],
        "advanced_skills": ["Django", "FastAPI", "React", "Docker", "Redis", "Microservices", "Kubernetes", "AWS", "CI/CD"],
        "mandatory_options": [
            ["Python", "REST APIs", "SQL"],
            ["JavaScript", "React", "Node.js"],
            ["Python", "Django", "PostgreSQL"]
        ],
        "typical_degrees": ["B.Tech Computer Science", "MCA", "B.Sc Computer Science", "BCA", "Information Technology"],
        "job_templates": [
            "We are hiring a {title} to develop scalable web APIs and backend microservices. You will collaborate with frontend developers and manage database schemas and cloud deployments.",
            "Seeking a hands-on {title} proficient in building enterprise web applications, maintaining RESTful services, and optimizing database queries.",
            "Growing product startup seeks a {title} to lead the engineering of core APIs, caching architectures, and server-side logic."
        ]
    },
    "DevOps / Cloud": {
        "titles": ["DevOps Engineer", "Cloud Infrastructure Engineer", "Site Reliability Engineer", "Platform Engineer"],
        "core_skills": ["Linux", "Docker", "Git", "Bash", "Networking", "Python", "CI/CD"],
        "advanced_skills": ["Kubernetes", "AWS", "Terraform", "Ansible", "Jenkins", "Prometheus", "Grafana", "Helm"],
        "mandatory_options": [
            ["Docker", "Kubernetes", "Linux"],
            ["AWS", "Terraform", "CI/CD"],
            ["Linux", "Docker", "CI/CD"]
        ],
        "typical_degrees": ["B.Tech Computer Science", "MCA", "B.E Electronics & Communication", "Information Technology"],
        "job_templates": [
            "We need a {title} to automate deployment workflows, manage Kubernetes clusters, and optimize multi-cloud infrastructure.",
            "Join our SRE team as a {title}. You will maintain high-availability systems, design CI/CD pipelines, and implement proactive observability.",
            "Seeking a {title} with expertise in Infrastructure-as-Code (Terraform) and container orchestration on AWS."
        ]
    },
    "Data Engineering": {
        "titles": ["Data Engineer", "Big Data Developer", "ETL Developer", "Analytics Engineer"],
        "core_skills": ["Python", "SQL", "Data Modeling", "ETL", "Git", "Linux", "PostgreSQL"],
        "advanced_skills": ["Apache Spark", "Airflow", "Snowflake", "Kafka", "Databricks", "AWS S3", "DBT"],
        "mandatory_options": [
            ["SQL", "Python", "ETL"],
            ["Apache Spark", "Airflow", "SQL"],
            ["Python", "Snowflake", "SQL"]
        ],
        "typical_degrees": ["B.Tech Computer Science", "MCA", "M.Tech Software Engineering", "B.Sc Information Systems"],
        "job_templates": [
            "We are looking for a {title} to build resilient batch and streaming data pipelines connecting our transactional databases to the data warehouse.",
            "Seeking an experienced {title} to orchestrate Airflow DAGs, optimize Spark queries, and design robust dimensional schemas.",
            "Join our enterprise data team as a {title} handling multi-terabyte data lakes and high-throughput real-time ingestion."
        ]
    },
    "Cybersecurity": {
        "titles": ["Cybersecurity Analyst", "Information Security Specialist", "SOC Analyst", "Vulnerability Assessment Engineer"],
        "core_skills": ["Network Security", "Linux", "SIEM", "Vulnerability Assessment", "Wireshark", "Python", "Firewalls"],
        "advanced_skills": ["Splunk", "Penetration Testing", "Incident Response", "OWASP", "Burp Suite", "Metasploit", "Cryptography"],
        "mandatory_options": [
            ["Network Security", "Linux", "Vulnerability Assessment"],
            ["SIEM", "Splunk", "Incident Response"],
            ["Network Security", "OWASP", "Python"]
        ],
        "typical_degrees": ["B.Tech Computer Science", "MCA in Cyber Security", "B.Sc Information Security", "M.Tech Cyber Forensics"],
        "job_templates": [
            "Seeking a diligent {title} to monitor SOC alerts, analyze potential intrusions, and conduct regular vulnerability assessments.",
            "We are hiring a {title} to lead penetration tests, audit application security against OWASP Top 10, and refine security policies.",
            "Defend enterprise assets as a {title} by managing SIEM tools, investigating anomalies, and responding to cyber threats."
        ]
    },
    "QA / Test Automation": {
        "titles": ["QA Automation Engineer", "Software Test Engineer", "SDET", "Quality Assurance Analyst"],
        "core_skills": ["Manual Testing", "Test Automation", "Selenium", "Postman", "JIRA", "Git", "SQL"],
        "advanced_skills": ["Pytest", "Cypress", "Playwright", "Java", "Python", "API Testing", "Performance Testing", "JMeter"],
        "mandatory_options": [
            ["Selenium", "Python", "Test Automation"],
            ["Postman", "API Testing", "Manual Testing"],
            ["Cypress", "JavaScript", "Test Automation"]
        ],
        "typical_degrees": ["BCA", "MCA", "B.Tech Computer Science", "B.Sc Computer Science"],
        "job_templates": [
            "Looking for a {title} to design automated test suites for web applications, execute regression test cycles, and report defects in JIRA.",
            "Seeking an SDET {title} with expertise in building robust test frameworks using Pytest/Selenium and integrating with CI/CD.",
            "Join our product team as a {title} to lead functional, performance, and API quality validation."
        ]
    },
    "Product Management": {
        "titles": ["Product Manager", "Associate Product Manager", "Technical Product Specialist"],
        "core_skills": ["Product Roadmap", "User Research", "Agile/Scrum", "JIRA", "Data Analytics", "Wireframing"],
        "advanced_skills": ["A/B Testing", "SQL", "Stakeholder Management", "Market Analysis", "PRD Writing", "Figma"],
        "mandatory_options": [
            ["Product Roadmap", "Agile/Scrum", "User Research"],
            ["JIRA", "Data Analytics", "Product Roadmap"],
            ["A/B Testing", "SQL", "PRD Writing"]
        ],
        "typical_degrees": ["MBA", "B.Tech + MBA", "BBA", "B.Tech Computer Science", "MCA"],
        "job_templates": [
            "We are seeking an APM / {title} to lead sprint planning, analyze feature metrics, and define product roadmaps with cross-functional stakeholders.",
            "Join as a {title} to drive customer discovery, author detailed PRDs, and guide development from ideation to release.",
            "Looking for a metrics-driven {title} with experience running A/B experiments and optimizing user conversion funnels."
        ]
    },
    "Non-Tech Unrelated": {
        "titles": ["Accountant", "Medical Nurse", "Store Sales Executive", "Customer Support Associate", "Primary School Teacher", "Civil Site Supervisor"],
        "core_skills": ["Tally ERP", "Bookkeeping", "Customer Service", "Billing", "MS Office", "Communication", "Inventory Management", "Patient Care", "AutoCAD"],
        "advanced_skills": ["Financial Auditing", "Taxation", "Clinical Care", "Retail Operations", "Curriculum Planning", "Surveying"],
        "mandatory_options": [
            ["Bookkeeping", "Tally ERP"],
            ["Customer Service", "Communication"],
            ["Patient Care", "Clinical Care"]
        ],
        "typical_degrees": ["B.Com", "M.Com", "B.Sc Nursing", "BA History", "B.E Civil Engineering", "High School Diploma"],
        "job_templates": [
            "Hiring a {title} to oversee everyday operations, customer interactions, and documentation.",
            "Seeking an experienced {title} to coordinate records, inventory, and regulatory paperwork."
        ]
    }
}

EDUCATION_LEVELS = {
    "High School": 1,
    "Diploma": 2,
    "BCA": 3,
    "B.Sc Computer Science": 3,
    "B.Com": 3,
    "BA": 3,
    "B.Tech in Computer Science": 4,
    "B.E Computer Science": 4,
    "B.Tech": 4,
    "MCA": 5,
    "M.Sc in Data Science": 5,
    "M.Tech": 5,
    "MBA": 5,
    "PhD in Computer Science": 6,
    "Unspecified": 0
}

EXPERIENCE_LEVELS = [
    ("Fresher / Student", 0.0, 0.8),
    ("Junior Professional", 1.0, 2.5),
    ("Mid-level Professional", 3.0, 5.5),
    ("Senior Professional", 6.0, 10.0),
    ("Lead / Staff", 11.0, 16.0)
]

def generate_resume_text(name, candidate_level, domain_key, skills, exp_years, degree, is_unrelated=False):
    """Generate a realistic unstructured resume string."""
    header = f"{name} | {name.lower().replace(' ', '.')}@example.com | (+91) 9876543210 | Bangalore, India\n"
    
    summary_choices = [
        f"Dedicated and detail-oriented {candidate_level} professional with strong interest in {domain_key}. Proven track record of delivering reliable solutions and collaborating across teams.",
        f"Analytical professional with practical hands-on experience in modern tools. Seeking opportunities to apply strong domain knowledge and problem-solving skills.",
        f"Motivated engineer experienced in agile workflows, system design, and software craftsmanship. Passionate about scalable architecture and high-impact software."
    ]
    summary = random.choice(summary_choices)
    
    # Skills section
    skills_text = ", ".join(skills)
    
    # Experience section
    if exp_years is None:
        exp_section = "EXPERIENCE:\nSoftware Intern / Project Contributor (Experience duration not explicitly specified in resume).\n- Built core modules and assisted senior developers with code refactoring."
    elif exp_years < 1:
        exp_section = (
            f"EXPERIENCE & INTERNSHIPS (0 - 1 Years, ~{exp_years:.1f} years total):\n"
            f"- Engineering Intern at Tech Innovators (6 months): Implemented feature enhancements, fixed bugs, and wrote unit tests.\n"
            f"- Academic Projects: Developed end-to-end prototype utilizing {', '.join(skills[:3])}."
        )
    elif exp_years <= 3:
        exp_section = (
            f"PROFESSIONAL EXPERIENCE ({exp_years:.1f} Years):\n"
            f"Software Engineer at Enterprise Systems (~{exp_years:.1f} years):\n"
            f"- Developed backend APIs and data processing scripts with {', '.join(skills[:4])}.\n"
            f"- Automated repetitive operational workflows and improved test coverage to over 85%.\n"
            f"- Participated in sprint ceremonies, code reviews, and architectural spikes."
        )
    else:
        exp_section = (
            f"PROFESSIONAL EXPERIENCE ({exp_years:.1f} Years):\n"
            f"Senior Specialist at Global Solutions ({exp_years:.1f} years):\n"
            f"- Architected distributed components and led technical implementation across key initiatives.\n"
            f"- Mentored junior team members, established CI/CD guidelines, and optimized performance bottlenecks using {', '.join(skills[:5])}.\n"
            f"- Coordinated cross-departmental delivery and reduced infrastructure latency by 32%."
        )
        
    # Education section
    if degree == "Unspecified":
        edu_section = "EDUCATION:\nFormal educational degree details not stated in resume."
    else:
        edu_section = f"EDUCATION:\n{degree} - Graduated with distinction from Reputed University."
        
    # Projects & Certifications
    proj_section = (
        f"KEY PROJECTS:\n"
        f"1. Scalable System Engine: Designed architecture using {skills[0] if skills else 'standard tech'} to process high throughput workloads.\n"
        f"2. Automated Analytics Pipeline: Deployed monitoring dashboards and processed datasets with {skills[1] if len(skills) > 1 else 'Python'}."
    )
    
    full_resume = f"{header}\nSUMMARY:\n{summary}\n\nTECHNICAL SKILLS:\n{skills_text}\n\n{exp_section}\n\n{edu_section}\n\n{proj_section}"
    return full_resume

def generate_jd_text(title, domain_key, req_skills, mandatory_skills, req_exp_years, req_degree):
    """Generate a realistic unstructured job description string."""
    template = random.choice(DOMAINS[domain_key]["job_templates"]).format(title=title)
    
    mandatory_str = ", ".join(mandatory_skills)
    req_skills_str = ", ".join(req_skills)
    
    jd = (
        f"JOB TITLE: {title}\n"
        f"DEPARTMENT: Engineering & Technology\n"
        f"ROLE OVERVIEW:\n{template}\n\n"
        f"MANDATORY REQUIREMENTS:\n"
        f"- Minimum {req_exp_years} years of demonstrable experience in relevant software or domain engineering.\n"
        f"- Mandatory Core Competencies: {mandatory_str}.\n"
        f"- Educational Qualification: Minimum {req_degree} or equivalent practical degree in computer science or related field.\n\n"
        f"NICE TO HAVE & DESIRED SKILLS:\n"
        f"- Proficient in: {req_skills_str}.\n"
        f"- Excellent problem solving, communicative clarity, and familiarity with collaborative version control (Git).\n"
        f"- Ability to thrive in fast-paced production environments with rigorous code standards."
    )
    return jd

NAMES = [
    "Aarav Sharma", "Priya Patel", "Rohan Verma", "Sneha Kulkarni", "Aditya Nair",
    "Ananya Rao", "Vikram Singh", "Pooja Hegde", "Rahul Deshmukh", "Kavya Iyer",
    "John Dsouza", "Deepak Gupta", "Neha Sundaram", "Karthik Reddy", "Meera Joshi",
    "Abhishek Chatterjee", "Divya Menon", "Siddharth Jain", "Ritu Bhattacharya", "Harish Kumar",
    "Tanya Sen", "Manish Tiwari", "Swati Pillai", "Gaurav Malhotra", "Bhavna Mishra"
]

def generate_dataset(num_samples=1350):
    """Generate balanced dataset across categories."""
    data = []
    
    # Target distribution:
    # 40% Suitable, 35% Partially Suitable, 25% Unsuitable
    target_counts = {
        "Suitable": int(num_samples * 0.40),
        "Partially Suitable": int(num_samples * 0.35),
        "Unsuitable": num_samples - int(num_samples * 0.40) - int(num_samples * 0.35)
    }
    
    tech_domains = [d for d in DOMAINS.keys() if d != "Non-Tech Unrelated"]
    
    # 1. GENERATE SUITABLE SAMPLES
    for i in range(target_counts["Suitable"]):
        domain = random.choice(tech_domains)
        title = random.choice(DOMAINS[domain]["titles"])
        mandatory = random.choice(DOMAINS[domain]["mandatory_options"])
        all_pool = list(set(DOMAINS[domain]["core_skills"] + DOMAINS[domain]["advanced_skills"]))
        
        # Required skills for JD
        req_skills = list(set(mandatory + random.sample(all_pool, random.randint(4, 7))))
        
        # Required experience: 0 to 8 years
        req_exp = round(random.uniform(0.5, 6.0), 1)
        req_degree = random.choice(["B.Tech in Computer Science", "MCA", "B.E Computer Science", "B.Sc Computer Science"])
        
        # Candidate details for SUITABLE:
        # Candidate has all mandatory skills, plus 80%+ of req_skills
        cand_skills = list(set(mandatory + random.sample(req_skills, random.randint(len(req_skills)-2, len(req_skills))) + random.sample(all_pool, random.randint(1, 3))))
        
        # Candidate experience matches or exceeds requirement
        cand_exp = round(req_exp + random.uniform(0.0, 3.5), 1)
        cand_degree = random.choice(["MCA", "B.Tech in Computer Science", "M.Tech in AI", "B.E Computer Science"])
        
        cand_name = random.choice(NAMES)
        level_name = "Senior" if cand_exp >= 5 else ("Mid-level" if cand_exp >= 2 else "Junior / Fresher")
        
        resume = generate_resume_text(cand_name, level_name, domain, cand_skills, cand_exp, cand_degree)
        jd = generate_jd_text(title, domain, req_skills, mandatory, req_exp, req_degree)
        
        data.append({
            "pair_id": f"PAIR_SUT_{i+1:04d}",
            "job_domain": domain,
            "job_title": title,
            "suitability": "Suitable",
            "candidate_name": cand_name,
            "candidate_skills": json.dumps(cand_skills),
            "required_skills": json.dumps(req_skills),
            "mandatory_skills": json.dumps(mandatory),
            "candidate_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "candidate_education": cand_degree,
            "required_education": req_degree,
            "resume_text": resume,
            "job_description": jd,
            "ground_truth_reason": f"Candidate possesses all mandatory skills ({', '.join(mandatory)}), exceeds required experience ({cand_exp} yrs vs {req_exp} yrs required), and holds suitable degree ({cand_degree})."
        })
        
    # 2. GENERATE PARTIALLY SUITABLE SAMPLES
    # Reasons for partially suitable:
    # A) Missing 1 mandatory skill but has strong experience
    # B) Has all mandatory skills but experience gap (e.g. 1 yr exp for 4 yr req role)
    # C) Missing general degree or lower qualification
    # D) Skills overlap is moderate (50% - 70%)
    # E) Missing explicit experience duration in resume (uncertainty)
    part_types = ["exp_gap", "missing_mandatory_one", "moderate_skills", "missing_exp_field", "qualification_gap"]
    for i in range(target_counts["Partially Suitable"]):
        domain = random.choice(tech_domains)
        title = random.choice(DOMAINS[domain]["titles"])
        mandatory = random.choice(DOMAINS[domain]["mandatory_options"])
        all_pool = list(set(DOMAINS[domain]["core_skills"] + DOMAINS[domain]["advanced_skills"]))
        req_skills = list(set(mandatory + random.sample(all_pool, random.randint(4, 7))))
        
        req_exp = round(random.uniform(3.0, 7.0), 1)
        req_degree = random.choice(["B.Tech in Computer Science", "MCA", "M.Tech in AI"])
        p_type = part_types[i % len(part_types)]
        
        cand_name = random.choice(NAMES)
        cand_degree = random.choice(["BCA", "B.Sc Computer Science", "B.Tech in Computer Science", "MCA"])
        
        if p_type == "exp_gap":
            # Has mandatory skills, but exp is notably lower
            cand_skills = list(set(mandatory + random.sample(req_skills, max(1, len(req_skills)-2))))
            cand_exp = round(max(0.5, req_exp - random.uniform(1.8, 3.5)), 1)
            reason = f"Candidate satisfies core technical skills but exhibits an experience shortfall ({cand_exp} yrs vs {req_exp} yrs required)."
        elif p_type == "missing_mandatory_one":
            # Missing exactly one mandatory skill, but adequate exp
            cand_skills = [s for s in mandatory[:-1]] + random.sample(all_pool, random.randint(4, 7))
            cand_exp = round(req_exp + random.uniform(0.0, 2.0), 1)
            reason = f"Candidate meets experience requirement ({cand_exp} yrs) but is missing mandatory competency: {mandatory[-1]}."
        elif p_type == "moderate_skills":
            # Covers ~50% of required skills
            cand_skills = random.sample(req_skills, max(2, len(req_skills)//2)) + random.sample(all_pool, 2)
            cand_exp = round(req_exp + random.uniform(-0.5, 1.0), 1)
            reason = "Candidate demonstrates moderate skill overlap (~50-60%) and marginal alignment with the job requirements."
        elif p_type == "missing_exp_field":
            # Experience unstated in resume
            cand_skills = list(set(mandatory + random.sample(req_skills, max(1, len(req_skills)-1))))
            cand_exp = None
            reason = "Resume indicates relevant project exposure and mandatory competencies, but formal duration of work experience is unstated."
        else: # qualification_gap
            cand_skills = list(set(mandatory + random.sample(req_skills, max(1, len(req_skills)-2))))
            cand_exp = round(req_exp + random.uniform(0.0, 1.5), 1)
            cand_degree = "Diploma in Computer Applications"
            reason = f"Candidate possesses required technical competencies but holds {cand_degree} whereas {req_degree} was required."
            
        level_name = "Junior" if (cand_exp or 0) < 2 else "Mid-level"
        resume = generate_resume_text(cand_name, level_name, domain, cand_skills, cand_exp, cand_degree)
        jd = generate_jd_text(title, domain, req_skills, mandatory, req_exp, req_degree)
        
        data.append({
            "pair_id": f"PAIR_PAR_{i+1:04d}",
            "job_domain": domain,
            "job_title": title,
            "suitability": "Partially Suitable",
            "candidate_name": cand_name,
            "candidate_skills": json.dumps(cand_skills),
            "required_skills": json.dumps(req_skills),
            "mandatory_skills": json.dumps(mandatory),
            "candidate_experience_years": cand_exp if cand_exp is not None else np.nan,
            "required_experience_years": req_exp,
            "candidate_education": cand_degree,
            "required_education": req_degree,
            "resume_text": resume,
            "job_description": jd,
            "ground_truth_reason": reason
        })
        
    # 3. GENERATE UNSUITABLE SAMPLES
    # Reasons for unsuitable:
    # A) Completely unrelated domain candidate (e.g. Accountant, Nurse, Sales applying for ML/DevOps)
    # B) Severe tech mismatch (e.g. Cybersecurity analyst with no web/JS skills applying for Frontend Lead)
    # C) Missing all mandatory requirements
    # D) Extreme experience mismatch (Fresher applying for Lead Architect requiring 10+ yrs)
    uns_types = ["non_tech", "cross_domain_mismatch", "missing_all_mandatory", "extreme_exp_mismatch"]
    for i in range(target_counts["Unsuitable"]):
        domain = random.choice(tech_domains)
        title = random.choice(DOMAINS[domain]["titles"])
        mandatory = random.choice(DOMAINS[domain]["mandatory_options"])
        all_pool = list(set(DOMAINS[domain]["core_skills"] + DOMAINS[domain]["advanced_skills"]))
        req_skills = list(set(mandatory + random.sample(all_pool, random.randint(4, 7))))
        req_exp = round(random.uniform(4.0, 10.0), 1)
        req_degree = random.choice(["B.Tech in Computer Science", "MCA", "M.Tech in AI"])
        
        u_type = uns_types[i % len(uns_types)]
        cand_name = random.choice(NAMES)
        
        if u_type == "non_tech":
            non_tech_info = DOMAINS["Non-Tech Unrelated"]
            cand_skills = random.sample(non_tech_info["core_skills"], 4) + random.sample(non_tech_info["advanced_skills"], 2)
            cand_exp = round(random.uniform(2.0, 8.0), 1)
            cand_degree = random.choice(non_tech_info["typical_degrees"])
            reason = f"Candidate profile is entirely non-technical ({cand_degree}, skills: {', '.join(cand_skills[:3])}) applying for technical role {title}."
            resume = generate_resume_text(cand_name, "Professional", "Non-Tech Unrelated", cand_skills, cand_exp, cand_degree, is_unrelated=True)
        elif u_type == "cross_domain_mismatch":
            # E.g. Cybersecurity or Product applying for ML or Frontend with 0 overlap
            alt_domain = "Product Management" if domain != "Product Management" else "DevOps / Cloud"
            alt_pool = DOMAINS[alt_domain]["core_skills"]
            cand_skills = random.sample(alt_pool, min(5, len(alt_pool)))
            cand_exp = round(random.uniform(2.0, 5.0), 1)
            cand_degree = random.choice(DOMAINS[alt_domain]["typical_degrees"])
            reason = f"Candidate possesses background in {alt_domain} with zero overlap with mandatory skills for {title}."
            resume = generate_resume_text(cand_name, "Specialist", alt_domain, cand_skills, cand_exp, cand_degree)
        elif u_type == "missing_all_mandatory":
            # Candidate has generic IT/soft skills or disjoint tools, missing all mandatory requirements
            cand_skills = ["MS Word", "Basic HTML", "Communication", "Time Management", "Customer Support"]
            cand_exp = round(random.uniform(1.0, 4.0), 1)
            cand_degree = "BA in Economics"
            reason = f"Candidate lacks all mandatory technical competencies ({', '.join(mandatory)}) and relevant engineering depth."
            resume = generate_resume_text(cand_name, "Associate", "General", cand_skills, cand_exp, cand_degree)
        else: # extreme_exp_mismatch
            # Fresher with basic academic knowledge applying to 8-10 yr Senior Architect
            cand_skills = mandatory[:1] + ["HTML", "C++"]
            cand_exp = 0.2
            cand_degree = "BCA"
            req_exp = 8.0
            reason = f"Candidate is an entry-level student ({cand_exp} yrs exp) applying for Senior role requiring {req_exp}+ years of experience and deep architectural mastery."
            resume = generate_resume_text(cand_name, "Fresher", domain, cand_skills, cand_exp, cand_degree)
            
        jd = generate_jd_text(title, domain, req_skills, mandatory, req_exp, req_degree)
        
        data.append({
            "pair_id": f"PAIR_UNS_{i+1:04d}",
            "job_domain": domain,
            "job_title": title,
            "suitability": "Unsuitable",
            "candidate_name": cand_name,
            "candidate_skills": json.dumps(cand_skills),
            "required_skills": json.dumps(req_skills),
            "mandatory_skills": json.dumps(mandatory),
            "candidate_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "candidate_education": cand_degree,
            "required_education": req_degree,
            "resume_text": resume,
            "job_description": jd,
            "ground_truth_reason": reason
        })
        
    df = pd.DataFrame(data)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df

def save_dataset_and_metadata(df, output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Save primary dataset files
    primary_csv = os.path.join(output_dir, "synthetic_resume_job_dataset.csv")
    compat_csv = os.path.join(output_dir, "raw_dataset.csv")
    df.to_csv(primary_csv, index=False)
    df.to_csv(compat_csv, index=False)
    
    # Execute Rigorous Data Quality Checks
    print("\n--- EXECUTING DATA QUALITY CHECKS ---")
    
    # 1. Row count & schema
    total_rows = len(df)
    expected_cols = [
        "pair_id", "job_domain", "job_title", "suitability", "candidate_name",
        "candidate_skills", "required_skills", "mandatory_skills",
        "candidate_experience_years", "required_experience_years",
        "candidate_education", "required_education", "resume_text",
        "job_description", "ground_truth_reason"
    ]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    assert len(missing_cols) == 0, f"Missing required columns: {missing_cols}"
    
    # 2. Null Checks
    null_counts = df[expected_cols].isna().sum().to_dict()
    # Only candidate_experience_years is permitted to be null (intentional missingness design)
    for col, count in null_counts.items():
        if col != "candidate_experience_years":
            assert count == 0, f"Unexpected null values found in column '{col}': {count}"
            
    # 3. Duplicate Checks
    unique_ids = df["pair_id"].nunique()
    assert unique_ids == total_rows, f"Duplicate pair_ids found: {total_rows - unique_ids}"
    
    text_pair_duplicates = df.duplicated(subset=["resume_text", "job_description"]).sum()
    assert text_pair_duplicates == 0, f"Duplicate (resume, JD) text pairs found: {text_pair_duplicates}"
    
    # 4. Class Balance Checks
    class_dist = df["suitability"].value_counts().to_dict()
    assert set(class_dist.keys()) == {"Suitable", "Partially Suitable", "Unsuitable"}
    for cls, count in class_dist.items():
        prop = count / total_rows
        assert 0.20 <= prop <= 0.50, f"Class '{cls}' out of balanced bounds: {prop:.2%}"
        
    # 5. Length & Vocabulary Quality
    df["resume_words"] = df["resume_text"].apply(lambda t: len(str(t).split()))
    df["jd_words"] = df["job_description"].apply(lambda t: len(str(t).split()))
    
    min_res_len = int(df["resume_words"].min())
    max_res_len = int(df["resume_words"].max())
    min_jd_len = int(df["jd_words"].min())
    max_jd_len = int(df["jd_words"].max())
    
    assert min_res_len >= 40, f"Resume text too short: {min_res_len} words"
    assert min_jd_len >= 30, f"JD text too short: {min_jd_len} words"
    
    quality_report = {
        "dataset_name": "CampusPe Synthetic Resume–Job Description Benchmark Dataset",
        "data_type": "SYNTHETIC_BENCHMARK",
        "synthetic_disclaimer": "This dataset consists of programmatically generated synthetic resumes and job descriptions created solely for evaluating machine learning suitability models. It does not contain actual human personal data and does not represent real-world hiring outcomes.",
        "total_records": total_rows,
        "schema_validation": "PASSED (all 15 standard columns present)",
        "null_value_audit": {
            "candidate_experience_years_null_count": int(null_counts["candidate_experience_years"]),
            "candidate_experience_years_null_rationale": "Intentional missingness: models must handle candidates who omit explicit experience duration without misclassifying them as outright rejections.",
            "other_columns_null_count": 0
        },
        "duplicate_audit": {
            "duplicate_pair_ids": 0,
            "duplicate_text_pairs": 0
        },
        "class_distribution": {
            k: {"count": int(v), "percentage": round(v / total_rows * 100, 2)}
            for k, v in class_dist.items()
        },
        "job_domain_coverage": df["job_domain"].value_counts().to_dict(),
        "text_length_statistics": {
            "resume_words": {
                "min": min_res_len,
                "max": max_res_len,
                "mean": round(float(df["resume_words"].mean()), 1),
                "std": round(float(df["resume_words"].std()), 1)
            },
            "jd_words": {
                "min": min_jd_len,
                "max": max_jd_len,
                "mean": round(float(df["jd_words"].mean()), 1),
                "std": round(float(df["jd_words"].std()), 1)
            }
        },
        "quality_status": "ALL_CHECKS_PASSED"
    }
    
    # Save metadata and quality report
    meta_path = os.path.join(output_dir, "dataset_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)
        
    report_path = os.path.join(output_dir, "data_quality_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)
        
    print(f"Dataset successfully saved to:\n  - {primary_csv}\n  - {compat_csv}")
    print(f"Quality report saved to: {report_path}")
    print(f"Total samples: {total_rows} | Classes: {class_dist}")
    print("Quality status: ALL CHECKS PASSED.")

if __name__ == "__main__":
    df = generate_dataset(num_samples=1350)
    save_dataset_and_metadata(df)

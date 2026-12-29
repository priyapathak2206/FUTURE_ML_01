"""
Reusable technical skill taxonomy and rule-based skill extractor for Task 3.

Pure Python standard-library implementation (no extra dependencies).
Uses curated word-boundary and context-aware regex patterns so that:
  - Special technical symbols (C++, C#, .NET, Node.js, SQL, CI/CD) match reliably.
  - Common synonyms/aliases (e.g., ML -> Machine Learning, JS -> JavaScript,
    sklearn -> Scikit-learn, postgres -> PostgreSQL) map to canonical names.
  - Ordinary English words (e.g., "go", "rest", "excel at", "Vitamin C", "R&D",
    "500 ml", "a red car") do NOT trigger false-positive skill matches.

Important: This module extracts skills only. It does NOT rank or score candidates.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Pattern, Tuple

# Type alias: (regex_pattern, regex_flags)
PatternSpec = Tuple[str, int]

# Special boundary helpers that handle non-word symbols (+, #, ., /)
LEFT_SYM = r"(?<![A-Za-z0-9])"
RIGHT_SYM = r"(?![A-Za-z0-9])"

# Curated taxonomy organized by domain -> canonical skill -> list of regex PatternSpecs
SKILL_TAXONOMY: Dict[str, Dict[str, List[PatternSpec]]] = {
    "Programming Languages": {
        "Python": [(r"\bpython\b", re.I)],
        "Java": [(r"\bjava\b(?!\s*script)", re.I)],
        "JavaScript": [(r"\bjavascript\b", re.I), (r"\bJS\b", 0)],
        "TypeScript": [(r"\btypescript\b", re.I)],
        "C++": [(rf"{LEFT_SYM}C\+\+{RIGHT_SYM}", re.I), (r"\bcpp\b", re.I)],
        "C#": [(rf"{LEFT_SYM}C#{RIGHT_SYM}", re.I), (r"\bcsharp\b", re.I)],
        "C": [
            # Require uppercase 'C' in an explicit programming context to avoid 'Grade C', 'Vitamin C', etc.
            (r"\b(?:programming\s+in|languages?[:\s]+)\s*C(?![A-Za-z0-9+#])", 0),
            (r"\bC(?![A-Za-z0-9+#])\s*(?:[,/&]|\band\b)\s*(?:C\+\+|C#|Java|Python|SQL|Perl|UNIX|Linux|Assembly)\b", 0),
            (r"\b(?:C\+\+|C#|Java|Python|Perl)\s*(?:[,/&]|\band\b)\s*C(?![A-Za-z0-9+#])", 0),
            (r"\bC\s+(?:programming|language)\b", 0),
        ],
        "R": [
            # Require explicit programming/analytics context so 'R&D', 'HR', or letters in words never match
            (r"\bRStudio\b", re.I),
            (r"\bR\s+(?:programming|language|scripts?|packages?)\b", 0),
            (r"\b(?:Python|SQL|SAS|SPSS|Stata|MATLAB|Tableau)\s*(?:[,/&]|\band\b)\s*R(?![A-Za-z0-9&])", 0),
            (r"\bR(?![A-Za-z0-9&])\s*(?:[,/&]|\band\b)\s*(?:Python|SQL|SAS|SPSS|Stata|MATLAB|Tableau)\b", 0),
        ],
        "Go": [(r"\bgolang\b", re.I), (r"\bGo\s+(?:programming|language)\b", 0)],
        "Ruby": [(r"\bruby\b", re.I)],
        "PHP": [(r"\bPHP\b", 0)],
        "Scala": [(r"\bscala\b", re.I)],
        "Kotlin": [(r"\bkotlin\b", re.I)],
        "Swift": [(r"\bswift\s+(?:programming|ios|language)\b", re.I), (r"\bSwift\b", 0)],
        "Bash": [(r"\bbash\b", re.I), (r"\bshell\s+scripting\b", re.I)],
        "Perl": [(r"\bperl\b", re.I)],
        "MATLAB": [(r"\bmatlab\b", re.I)],
    },
    "Web Development": {
        "HTML": [(r"\bhtml5?\b", re.I)],
        "CSS": [(r"\bcss3?\b", re.I)],
        "React": [(r"\breact(?:\.js|js)?\b", re.I)],
        "Angular": [(r"\bangular(?:js|\.js)?\b", re.I)],
        "Vue.js": [(r"\bvue(?:\.js|js)\b", re.I)],
        "Node.js": [(rf"{LEFT_SYM}node\.?js{RIGHT_SYM}", re.I)],
        "Django": [(r"\bdjango\b", re.I)],
        "Flask": [(r"\bflask\b", re.I)],
        "FastAPI": [(r"\bfastapi\b", re.I)],
        "Spring Boot": [(r"\bspring\s+boot\b", re.I)],
        "Express.js": [(rf"{LEFT_SYM}express\.?js{RIGHT_SYM}", re.I)],
        "REST API": [(r"\brest(?:ful)?\s+apis?\b", re.I)],
        "GraphQL": [(r"\bgraphql\b", re.I)],
        ".NET": [(rf"{LEFT_SYM}\.NET{RIGHT_SYM}", re.I), (r"\bdotnet\b", re.I)],
        "ASP.NET": [(rf"{LEFT_SYM}ASP\.NET{RIGHT_SYM}", re.I)],
        "Bootstrap": [(r"\bbootstrap\b", re.I)],
        "jQuery": [(r"\bjquery\b", re.I)],
        "Tailwind CSS": [(r"\btailwind\s*css\b", re.I)],
    },
    "Data Science and Machine Learning": {
        "Machine Learning": [(r"\bmachine\s+learning\b", re.I), (r"\bML\b", 0)],
        "Deep Learning": [(r"\bdeep\s+learning\b", re.I)],
        "Natural Language Processing": [(r"\bnatural\s+language\s+processing\b", re.I), (r"\bNLP\b", 0)],
        "Computer Vision": [(r"\bcomputer\s+vision\b", re.I)],
        "Scikit-learn": [(r"\bscikit[\s-]?learn\b", re.I), (r"\bsklearn\b", re.I)],
        "TensorFlow": [(r"\btensorflow\b", re.I)],
        "PyTorch": [(r"\bpytorch\b", re.I)],
        "Keras": [(r"\bkeras\b", re.I)],
        "XGBoost": [(r"\bxgboost\b", re.I)],
        "LightGBM": [(r"\blightgbm\b", re.I)],
        "Pandas": [(r"\bpandas\b", re.I)],
        "NumPy": [(r"\bnumpy\b", re.I)],
        "SciPy": [(r"\bscipy\b", re.I)],
        "Feature Engineering": [(r"\bfeature\s+engineering\b", re.I)],
        "Predictive Modeling": [(r"\bpredictive\s+model(?:ing|ling|s)?\b", re.I)],
        "Time Series Analysis": [(r"\btime[\s-]series(?:\s+analysis|\s+forecasting)?\b", re.I)],
        "Statistical Modeling": [(r"\bstatistical\s+model(?:ing|ling|s)?\b", re.I)],
        "A/B Testing": [(r"\ba/b\s+test(?:ing|s)?\b", re.I)],
        "Neural Networks": [(r"\bneural\s+networks?\b", re.I)],
        "Generative AI": [(r"\bgenerative\s+ai\b", re.I), (r"\bgen\s*ai\b", re.I)],
        "LLMs": [(r"\blarge\s+language\s+models?\b", re.I), (r"\bLLMs?\b", 0)],
        "Exploratory Data Analysis": [(r"\bexploratory\s+data\s+analysis\b", re.I), (r"\bEDA\b", 0)],
    },
    "Databases": {
        "SQL": [(r"\bsql\b", re.I), (r"\bt-sql\b", re.I), (r"\bpl/sql\b", re.I)],
        "MySQL": [(r"\bmysql\b", re.I)],
        "PostgreSQL": [(r"\bpostgresql\b", re.I), (r"\bpostgres\b", re.I)],
        "Oracle": [(r"\boracle\b", re.I)],
        "SQL Server": [(r"\bsql\s+server\b", re.I), (r"\bmssql\b", re.I), (r"\bms\s+sql\b", re.I)],
        "SQLite": [(r"\bsqlite\b", re.I)],
        "MongoDB": [(r"\bmongodb\b", re.I)],
        "Redis": [(r"\bredis\b", re.I)],
        "Cassandra": [(r"\bcassandra\b", re.I)],
        "Elasticsearch": [(r"\belasticsearch\b", re.I)],
        "Snowflake": [(r"\bsnowflake\b", re.I)],
        "BigQuery": [(r"\bbigquery\b", re.I)],
        "Redshift": [(r"\bredshift\b", re.I)],
        "ETL": [(r"\bETL\b", 0)],
        "Data Warehousing": [(r"\bdata\s+warehous(?:e|ing)\b", re.I)],
        "NoSQL": [(r"\bnosql\b", re.I)],
    },
    "Cloud and DevOps": {
        "AWS": [(r"\bAWS\b", 0), (r"\bamazon\s+web\s+services\b", re.I)],
        "Azure": [(r"\bazure\b", re.I)],
        "Google Cloud Platform": [(r"\bgoogle\s+cloud(?:\s+platform)?\b", re.I), (r"\bGCP\b", 0)],
        "Docker": [(r"\bdocker\b", re.I)],
        "Kubernetes": [(r"\bkubernetes\b", re.I), (r"\bk8s\b", re.I)],
        "CI/CD": [(rf"{LEFT_SYM}CI/CD{RIGHT_SYM}", re.I), (r"\bcontinuous\s+integration\b", re.I)],
        "Jenkins": [(r"\bjenkins\b", re.I)],
        "GitHub Actions": [(r"\bgithub\s+actions\b", re.I)],
        "GitLab CI": [(r"\bgitlab\s+ci\b", re.I)],
        "Terraform": [(r"\bterraform\b", re.I)],
        "Ansible": [(r"\bansible\b", re.I)],
        "Linux": [(r"\blinux\b", re.I)],
        "Unix": [(r"\bunix\b", re.I)],
        "Nginx": [(r"\bnginx\b", re.I)],
        "Apache": [(r"\bapache\b(?!\s+(?:spark|airflow|hadoop|kafka))", re.I)],
        "Microservices": [(r"\bmicroservices?\b", re.I)],
        "Serverless": [(r"\bserverless\b", re.I)],
    },
    "Data Analytics": {
        "Tableau": [(r"\btableau\b", re.I)],
        "Power BI": [(r"\bpower\s*bi\b", re.I)],
        "Excel": [(r"\b(?:microsoft|ms)\s+excel\b", re.I), (r"\bExcel\b", 0)],
        "Looker": [(r"\blooker\b", re.I)],
        "Data Visualization": [(r"\bdata\s+visuali[sz]ation\b", re.I)],
        "Business Intelligence": [(r"\bbusiness\s+intelligence\b", re.I), (r"\bBI\b", 0)],
        "Dashboarding": [(r"\bdashboards?\b", re.I), (r"\bdashboarding\b", re.I)],
        "Google Analytics": [(r"\bgoogle\s+analytics\b", re.I)],
        "Statistics": [(r"\bstatistics\b", re.I)],
        "Regression Analysis": [(r"\bregression\s+analysis\b", re.I)],
        "Data Mining": [(r"\bdata\s+mining\b", re.I)],
        "Data Cleaning": [(r"\bdata\s+cleaning\b", re.I), (r"\bdata\s+wrangling\b", re.I)],
        "Forecasting": [(r"\bforecasting\b", re.I)],
        "KPI Reporting": [(r"\bkpi\s+report(?:ing|s)?\b", re.I), (r"\bKPIs?\b", 0)],
        "Matplotlib": [(r"\bmatplotlib\b", re.I)],
        "Seaborn": [(r"\bseaborn\b", re.I)],
        "Plotly": [(r"\bplotly\b", re.I)],
        "SAS": [(r"\bSAS\b", 0)],
        "SPSS": [(r"\bSPSS\b", 0)],
        "Stata": [(r"\bstata\b", re.I)],
    },
    "Tools and Frameworks": {
        "Git": [(r"\bgit\b(?!\s*hub|\s*lab)", re.I)],
        "GitHub": [(r"\bgithub\b", re.I)],
        "GitLab": [(r"\bgitlab\b", re.I)],
        "Bitbucket": [(r"\bbitbucket\b", re.I)],
        "Jira": [(r"\bjira\b", re.I)],
        "Confluence": [(r"\bconfluence\b", re.I)],
        "Jupyter Notebook": [(r"\bjupyter(?:\s+notebook|\s+lab)?\b", re.I)],
        "Apache Spark": [(r"\bapache\s+spark\b", re.I), (r"\bspark\b", re.I)],
        "PySpark": [(r"\bpyspark\b", re.I)],
        "Hadoop": [(r"\bhadoop\b", re.I)],
        "Apache Airflow": [(r"\b(?:apache\s+)?airflow\b", re.I)],
        "Kafka": [(r"\b(?:apache\s+)?kafka\b", re.I)],
        "Unit Testing": [(r"\bunit\s+test(?:ing|s)?\b", re.I)],
        "Pytest": [(r"\bpytest\b", re.I)],
        "Agile": [(r"\bagile\b", re.I)],
        "Scrum": [(r"\bscrum\b", re.I)],
        "Postman": [(r"\bpostman\b", re.I)],
        "Swagger": [(r"\bswagger\b", re.I)],
        "VS Code": [(r"\bvs\s*code\b", re.I), (r"\bvisual\s+studio\s+code\b", re.I)],
    },
}

# Precompile all patterns once at import time for fast extraction
_COMPILED_TAXONOMY: List[Tuple[str, str, List[Pattern[str]]]] = []
SKILL_TO_CATEGORY: Dict[str, str] = {}

for _category, _skills in SKILL_TAXONOMY.items():
    for _skill, _specs in _skills.items():
        _compiled = [re.compile(pat, flags) for pat, flags in _specs]
        _COMPILED_TAXONOMY.append((_category, _skill, _compiled))
        SKILL_TO_CATEGORY[_skill] = _category


def _safe_text(text: object) -> str:
    """Safely convert any input (including None or NaN) into a string."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    return str(text).strip()


def extract_skills(text: object) -> List[str]:
    """
    Extract canonical technical skills from any text (resume or job description).
    Returns a sorted list of unique canonical skill names.
    Handles None, NaN, and empty strings safely by returning [].
    """
    s = _safe_text(text)
    if not s:
        return []

    found = set()
    for _, skill_name, patterns in _COMPILED_TAXONOMY:
        if any(p.search(s) for p in patterns):
            found.add(skill_name)
    return sorted(found)


def extract_skills_by_category(text: object) -> Dict[str, List[str]]:
    """Return extracted skills grouped by taxonomy category."""
    s = _safe_text(text)
    if not s:
        return {}

    grouped: Dict[str, List[str]] = {}
    for category, skill_name, patterns in _COMPILED_TAXONOMY:
        if any(p.search(s) for p in patterns):
            grouped.setdefault(category, []).append(skill_name)
    return {cat: sorted(vals) for cat, vals in grouped.items()}


def get_taxonomy_summary() -> Dict[str, int]:
    """Return count of canonical skills per taxonomy category."""
    return {cat: len(skills) for cat, skills in SKILL_TAXONOMY.items()}


def parse_job_description_sections(raw_text: str) -> Dict[str, str]:
    """
    Parse structured headings from a job description text file:
      - job_title
      - required_text
      - preferred_text
      - full_text
    """
    text = _safe_text(raw_text)
    title_match = re.search(r"^Job Title:\s*(.+)$", text, flags=re.MULTILINE | re.IGNORECASE)
    req_match = re.search(
        r"^Required Skills:\s*(.*?)(?=^Preferred Skills:|^Responsibilities:|^Experience\s*/\s*Qualifications:|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    pref_match = re.search(
        r"^Preferred Skills:\s*(.*?)(?=^Responsibilities:|^Experience\s*/\s*Qualifications:|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )

    return {
        "job_title": title_match.group(1).strip() if title_match else "Unknown Title",
        "required_text": req_match.group(1).strip() if req_match else "",
        "preferred_text": pref_match.group(1).strip() if pref_match else "",
        "full_text": text,
    }


def run_validation_tests() -> List[Dict[str, object]]:
    """Run deterministic unit tests covering detection, synonyms, special terms, false positives, and empty inputs."""
    cases = [
        {
            "name": "Known core skills",
            "text": "Experienced with Python, SQL, Pandas, NumPy, Docker, and Git.",
            "must_include": ["Python", "SQL", "Pandas", "NumPy", "Docker", "Git"],
            "must_exclude": ["R", "Go", "C++", "Java"],
        },
        {
            "name": "Synonyms map to canonical names",
            "text": "Built ML and NLP pipelines using sklearn, JS, postgres, k8s, GCP, and PowerBI.",
            "must_include": [
                "Machine Learning", "Natural Language Processing", "Scikit-learn",
                "JavaScript", "PostgreSQL", "Kubernetes", "Google Cloud Platform", "Power BI",
            ],
            "must_exclude": ["Java"],
        },
        {
            "name": "Special symbols preserved (C++, C#, .NET, Node.js, SQL, CI/CD)",
            "text": "Backend stack: C++, C#, .NET, Node.js, SQL, and CI/CD pipelines.",
            "must_include": ["C++", "C#", ".NET", "Node.js", "SQL", "CI/CD"],
            "must_exclude": ["C", "Java"],
        },
        {
            "name": "False positive guard — ordinary words",
            "text": "I excel at helping a red car go fast during rest breaks. Volume is 500 ml. Grade C, Vitamin C, R&D, HR team.",
            "must_include": [],
            "must_exclude": ["R", "C", "Go", "Excel", "REST API", "Machine Learning", "SQL"],
        },
        {
            "name": "Context-aware R & Go detection",
            "text": "Statistical modeling in Python, R, and SAS using RStudio plus Golang microservices.",
            "must_include": ["Python", "R", "SAS", "Go", "Microservices", "Statistical Modeling"],
            "must_exclude": ["C"],
        },
        {
            "name": "Java vs JavaScript distinction",
            "text": "Frontend developer skilled in JavaScript and React only.",
            "must_include": ["JavaScript", "React"],
            "must_exclude": ["Java"],
        },
        {
            "name": "Empty / whitespace / None / NaN inputs",
            "inputs": ["", "   ", None, float("nan")],
            "expect_empty": True,
        },
    ]

    results = []
    for case in cases:
        if case.get("expect_empty"):
            passed = all(extract_skills(val) == [] for val in case["inputs"])
            results.append({
                "Test": case["name"],
                "Passed": passed,
                "Details": "All empty/missing inputs returned []" if passed else "Non-empty output returned",
            })
        else:
            found = set(extract_skills(case["text"]))
            missing = [s for s in case["must_include"] if s not in found]
            unwanted = [s for s in case["must_exclude"] if s in found]
            passed = (len(missing) == 0) and (len(unwanted) == 0)
            details = f"found={sorted(found)}"
            if missing:
                details += f" | MISSING={missing}"
            if unwanted:
                details += f" | FALSE_POS={unwanted}"
            results.append({
                "Test": case["name"],
                "Passed": passed,
                "Details": details,
            })

    return results


if __name__ == "__main__":
    test_results = run_validation_tests()
    for row in test_results:
        status = "PASS" if row["Passed"] else "FAIL"
        print(f"[{status}] {row['Test']}: {row['Details']}")
    assert all(r["Passed"] for r in test_results), "One or more validation tests failed!"
    print(f"\nTaxonomy total: {len(SKILL_TO_CATEGORY)} canonical skills across {len(SKILL_TAXONOMY)} categories.")

# Task 3: Resume Screening

**Status:** Complete — Phases 1–4 Implemented & Verified (Educational Screening-Support Prototype)

## Overview

This project is part of the **Future Interns Machine Learning Internship**. It aims to develop an explainable resume screening and job-description matching system that extracts candidate technical skills, compares resumes with job descriptions via TF-IDF + Cosine Similarity and required-skill overlap, ranks candidates transparently, and identifies missing required skills.

> **Fairness & Privacy:** No names, age, gender, nationality, or address details are used for candidate scoring. Automated screening is strictly a decision-support tool, not a standalone hiring decision maker.

## Dataset Source, License & Provenance

- **Canonical Dataset:** [`snehaanbhawal/resume-dataset` (Kaggle)](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
- **Download Path Used (CSV only, no PDF archive):** Public **`CC0-1.0`** Hugging Face mirror [`opensporks/resumes`](https://huggingface.co/datasets/opensporks/resumes) (`Resume/Resume.csv`, `converted_from: kaggle`, `kaggle_id: snehaanbhawal/resume-dataset`)
- **License:** `CC0-1.0` (Public Domain)
- **Original Data Origin:** LiveCareer public resume examples/templates
- **Local File:** `data/raw/Resume.csv` (`56,273,235` bytes, SHA-256 `816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d`, preserved unchanged)

## Phase 1 Summary — Dataset Inspection

- **Raw shape:** `2,484` rows × `4` columns (`ID`, `Resume_str`, `Resume_html`, `Category`)
- **Unique categories:** `24` (`INFORMATION-TECHNOLOGY`: `120`, `BUSINESS-DEVELOPMENT`: `120`, `ENGINEERING`/`ACCOUNTANT`/`FINANCE`/`ADVOCATE`/`CHEF`: `118` each, down to `BPO`: `22`)
- **Data quality findings:** `0` `NaN` values, **`1`** whitespace-only `Resume_str` (`ID=12632728`, `0` words), **`2`** duplicate `Resume_str` records (`4` rows total: `FINANCE` `19147603`/`28398216`, `AVIATION` `16850314`/`37473139`)
- **Formatting & anonymization markers:** `'Company Name'` (`2,483` rows), `'City , State'` (`2,362` rows), HTML entities (`8` rows), HTML tags (`0` rows)
- **PII audit (raw):** email-like (`19`), phone-like (`57`), URL/LinkedIn/GitHub (`99`), SSN-like (`0`)

## Phase 2 Summary — Resume Text Preprocessing

Implemented in [notebooks/02_resume_text_preprocessing.ipynb](./notebooks/02_resume_text_preprocessing.ipynb) (`14` cells, `0` error cells).

### Methodology
1. Preserved `data/raw/Resume.csv` untouched (verified identical size and SHA-256 before and after).
2. Removed `1` whitespace-only resume (`ID=12632728`) and `2` duplicate `Resume_str` records keeping first occurrence (`ID=28398216`, `ID=37473139`).
3. Preserved original `ID` and `Category` verbatim for traceability.
4. Decoded HTML entities (`html.unescape()`), stripped any defensive HTML tags, normalized Unicode quotes/dashes/non-breaking spaces/bullets, and collapsed whitespace/line breaks.
5. Redacted contact details (emails, phone numbers, URLs/LinkedIn/GitHub links, SSN-like patterns, dangling empty labels) by replacing them with single spaces.
6. Removed generic LiveCareer anonymization placeholders (`Company Name`, `City , State`).
7. **Preserved natural casing and technical punctuation verbatim** (`C++`, `C#`, `.NET`, `Node.js`, `SQL`, `CI/CD`, `JavaScript`, `Python`, ML terminology) and applied **no aggressive stop-word removal**.

### Verified Results (`data/processed_resumes.csv`)
- **Row counts:** `2,484` raw → **`2,481` cleaned rows × `5` columns** (`ID`, `Category`, `clean_resume_text`, `word_count`, `character_count`; `14,434,550` bytes)
- **Integrity checks:** `0` `NaN`s, `0` blank/empty `clean_resume_text`, `0` zero-word rows, `0` duplicate `ID`s, `0` duplicate `clean_resume_text`
- **PII redaction verification (on the 2,481 deduplicated rows):**
  - Email-like: `19` → **`0`**
  - Phone-like: `56` → **`0`**
  - URL / LinkedIn / GitHub: `99` → **`0`**
  - SSN-like: `0` → **`0`**
- **Boilerplate & HTML entity cleanup:** `'Company Name'` `2,481` → **`0`**, `'City , State'` `2,360` → **`0`**, standard HTML entities `4` → **`0`**
- **Technical term preservation (case-sensitive on real resumes):** `C++` (`64`→`64`), `C#` (`38`→`38`), `.NET` (`18`→`18`), `Node.js` (`0`→`0`), `SQL` (`177`→`177`), `CI/CD` (`0`→`0`), `JavaScript` (`47`→`47`), `Python` (`39`→`39`) — **100% preserved**, plus **synthetic unit test PASSED** covering all 8 terms alongside fake email/phone/LinkedIn/GitHub/placeholders/`&rsquo;`.
- **Length statistics (`2,481` resumes):**
  - Words: mean `781.93`, std `366.16`, min `95`, median `728`, 95th percentile `1,356`, max `5,168`
  - Characters: mean `5,783.74`, std `2,659.49`, min `597`, median `5,403`, 95th percentile `10,078`, max `35,090`

## Phase 3 Summary — Technical Job Descriptions & Skill Extraction

Implemented in [src/skill_extractor.py](./src/skill_extractor.py) and executed in [notebooks/03_skill_extraction_and_jd_parsing.ipynb](./notebooks/03_skill_extraction_and_jd_parsing.ipynb) (`16` cells, `0` error cells). **No resume–job matching, candidate scoring, ranking, or automated selection/rejection was performed.**

### Sample Job Descriptions (`data/job_descriptions/`)
Three original, project-created **sample** job descriptions (**not actual company vacancies**), each containing Job Title, Role Summary, Required Skills, Preferred Skills, Responsibilities, and Experience/Qualifications:
- [data_scientist_ml_engineer.txt](./data/job_descriptions/data_scientist_ml_engineer.txt) — `16` required skills, `20` preferred skills
- [python_backend_developer.txt](./data/job_descriptions/python_backend_developer.txt) — `18` required skills, `18` preferred skills
- [data_analyst.txt](./data/job_descriptions/data_analyst.txt) — `13` required skills, `23` preferred skills

### Skill Taxonomy & Safeguards (`src/skill_extractor.py`)
Pure Python standard-library regex extractor with **`129` canonical skills across `7` categories**:
- `Programming Languages` (`17`), `Web Development` (`18`), `Data Science and Machine Learning` (`22`), `Databases` (`16`), `Cloud and DevOps` (`17`), `Data Analytics` (`20`), `Tools and Frameworks` (`19`)
- **Synonyms:** `ML` → `Machine Learning`, `NLP` → `Natural Language Processing`, `sklearn` → `Scikit-learn`, `JS` → `JavaScript`, `postgres` → `PostgreSQL`, `k8s` → `Kubernetes`, `GCP` → `Google Cloud Platform`, `PowerBI` → `Power BI`, etc.
- **Special terms & false-positive guards:** non-alphanumeric boundaries for `C++`, `C#`, `.NET`, `Node.js`, `SQL`, `CI/CD`; context-aware matching for `R`, `C`, and `Go` (avoiding `"R&D"`, `"Grade C"`, `"Vitamin C"`, verb `"go"`); case-sensitive acronyms (`ML`, `JS`, `AWS`, `SAS`, `SPSS`, `BI`, `ETL`, `KPI`); titlecase `Excel` (avoiding `"excel at"`); negative lookahead so `"JavaScript"` does not trigger `"Java"`.

### Validation & Verified Results
- **Unit tests:** **`7/7` PASSED** (core skills, synonyms, special symbols `C++`/`C#`/`.NET`/`Node.js`/`SQL`/`CI/CD`, ordinary-word false-positive guard, context-aware `R`/`Go`, `Java` vs. `JavaScript`, and `""`/`"   "`/`None`/`NaN` handling).
- **Resume extraction (`data/resumes_with_skills.csv`):** `2,481` rows × `5` columns (`ID`, `Category`, `clean_resume_text` preserved verbatim, `extracted_skills`, `skill_count`).
  - Resumes with `>= 1` skill: **`1,399` (`56.39%`)** | `0` skills: **`1,082` (`43.61%`)** (expected given non-IT categories like Chef, Apparel, Fitness, Teacher).
  - Distinct skills detected `>= 1` time: **`99 / 129`**.
  - `skill_count`: mean `1.36`, std `2.59`, median `1`, 90th percentile `3`, 95th percentile `5`, max `33`.
- **Top detected skills:** `Excel` (`906`, `36.52%`), `Forecasting` (`233`, `9.39%`), `SQL` (`178`, `7.17%`), `Oracle` (`171`, `6.89%`), `HTML` (`152`, `6.13%`), `Statistics` (`138`, `5.56%`), `Linux` (`87`, `3.51%`).
- **Top categories by avg. skills/resume:** `INFORMATION-TECHNOLOGY` (`3.69`), `ENGINEERING` (`3.14`), `CONSULTANT` (`2.92`), `DIGITAL-MEDIA` (`2.40`); lowest: `TEACHER` (`0.32`), `CHEF` (`0.43`), `FITNESS` (`0.50`).
- **Ambiguous/special-symbol audit (real resumes):** `R` (`13`), `C` (`12`), `Go` (`0`), `C++` (`67`), `C#` (`38`), `.NET` (`30`), `Node.js` (`2`), `SQL` (`178`), `CI/CD` (`5`), `Java` (`64`), `JavaScript` (`57`), `Excel` (`906`).
- **Limitations:** No accuracy/F1 score is claimed because no manually labeled skill ground truth exists for these resumes; rule-based extraction can miss out-of-taxonomy skills/misspellings and does not distinguish proficiency level or years of experience. Also note phrase overlap inside JDs (`"SQL Server"` also triggers `"SQL"`, `"GitHub Actions"` also triggers `"GitHub"`).

## Phase 4 Summary — Resume–JD Matching, Ranking & Skill Gap Analysis

Implemented in [src/matcher.py](./src/matcher.py) and executed in [notebooks/04_resume_jd_matching_and_ranking.ipynb](./notebooks/04_resume_jd_matching_and_ranking.ipynb) (`16` cells, `0` error cells). All **`2,481` resumes** were evaluated against all **`3` sample job descriptions** (`7,443` candidate–job pairs).

### Matching Methodology & Formula
1. **TF-IDF Vectorization:** Scikit-learn `TfidfVectorizer` with `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `max_features=30,000`, `sublinear_tf=True`, **no stop-word removal**, and a **symbol-safe `token_pattern`** preserving `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, and `SQL`.
2. **Cosine Similarity:** Computed between each resume vector and each JD vector. Both raw numerical cosine similarity (`raw_cosine_similarity` in `[0, 1]`) and percentage (`text_similarity_score` in `[0, 100]`) are saved.
3. **Required vs. Preferred Skill Matching (separate):**
   - `required_skill_match_score = (|matched_required_skills| / |required_skills|) × 100` (returns `0.0` safely if empty)
   - `preferred_skill_match_score = (|matched_preferred_skills| / |preferred_skills|) × 100` (returns `0.0` safely if empty)
4. **Experimental Composite Score (all components scaled `0–100`):**
   ```text
   composite_score = (0.50 * text_similarity_score)
                   + (0.40 * required_skill_match_score)
                   + (0.10 * preferred_skill_match_score)
   ```
   > *These weights are **experimental initial heuristics** and are **not validated against real hiring outcomes**.*
5. **Deterministic Tie-Breaking (per `job_title`):**
   Sorted by `composite_score` ↓, `required_skill_match_score` ↓, `text_similarity_score` ↓, `preferred_skill_match_score` ↓, and `resume_id` ↑ (guarantees unique, reproducible ordering).

### Verified Matching & Ranking Results

| Job Description (Sample) | Mean Text Sim | Median Text Sim | Max Text Sim | Mean Req. Match | Max Req. Match | Mean Composite | Max Composite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Data Analyst** | 3.54 | 3.25 | 21.73 | 4.66 | 69.23 | 3.76 | **39.00** |
| **Python Backend Developer** | 3.14 | 2.72 | 18.06 | 1.15 | 55.56 | 2.07 | **33.48** |
| **Data Scientist / ML Engineer** | 3.14 | 2.87 | 15.07 | 0.71 | 56.25 | 1.92 | **28.16** |

**Top 3 Ranked Candidates per Sample Role (ID & Category only — no PII):**
- **Data Analyst:** `#1` ID `18448085` (`AUTOMOBILE`, `39.00`), `#2` ID `42156237` (`DIGITAL-MEDIA`, `35.01`), `#3` ID `18067556` (`INFORMATION-TECHNOLOGY`, `32.81`)
- **Data Scientist / ML Engineer:** `#1` ID `50328713` (`ENGINEERING`, `28.16`), `#2` ID `18448085` (`AUTOMOBILE`, `27.35`), `#3` ID `12011623` (`ENGINEERING`, `23.03`)
- **Python Backend Developer:** `#1` ID `83816738` (`INFORMATION-TECHNOLOGY`, `33.48`), `#2` ID `21297521` (`BANKING`, `31.36`), `#3` ID `22351830` (`CONSULTANT`, `26.10`)

**Most Frequently Missing Required Skills (out of `2,481` resumes):**
- **Data Analyst:** `NumPy` (`99.96%`), `Data Cleaning` (`99.92%`), `Power BI` (`99.88%`)
- **Data Scientist / ML Engineer:** `Feature Engineering` (`100.00%`), `Jupyter Notebook` (`100.00%`), `NumPy` (`99.96%`)
- **Python Backend Developer:** `Django` (`100.00%`), `FastAPI` (`100.00%`), `Pytest` (`100.00%`)

### Validation Tests (`src/matcher.py` — `8/8` PASSED)
- TF-IDF vectorization & special tokens (`c++`, `c#`, `.net`, `node.js`, `ci/cd`, `python`, `sql`, `pandas`)
- Cosine similarity exact bounds (`identical = 1.0000`, `disjoint = 0.0000`)
- Required-skill overlap & missing-skill detection
- Preferred-skill separation & composite formula check
- Empty resume & empty JD safe handling
- All scores strictly within `[0, 100]`
- Reproducible deterministic ranking & tie-breaking (`resume_id` asc)
- Zero duplicate `(resume_id, job_title)` combinations (verified in both unit tests and full `7,443`-row output)

### Limitations, Fairness & Responsible-Use Disclaimer
- **Educational prototype:** This project is strictly an educational screening-support and skill-analysis prototype — **not** an automated hiring or rejection system.
- **No ground-truth hiring labels:** There is no verified dataset mapping candidate suitability for these sample JDs, so **no accuracy, precision, recall, or F1 scores are claimed** for ranking quality.
- **Corpus & taxonomy dependence:** Scores reflect the `LiveCareer` dataset (mostly non-IT professions and older resume phrasing, explaining why modern tools like `FastAPI`, `Pytest`, and `Power BI` appear rarely or never) and our curated `129`-skill taxonomy.
- **Zero-skill caveat:** A `0%` skill match or low similarity score **does not prove a candidate lacks skills** — candidates may use synonyms, abbreviations, implied experience, or formats not captured by the extractor.
- **Ranking is not a hiring recommendation:** Keyword-based matching is vulnerable to phrasing differences and keyword stuffing, and ignores depth of experience, project impact, soft skills, and domain context.
- **Protected attributes excluded:** Names, age, gender, nationality, and addresses are never used in scoring.
- **Human review required:** Qualified human reviewers must make all real-world recruitment and employment decisions.

## Folder Structure & Outputs

| Path | Description |
| :--- | :--- |
| [data/raw/Resume.csv](./data/raw/Resume.csv) | Original downloaded CSV (`56,273,235` bytes, SHA-256 unchanged) |
| [data/processed_resumes.csv](./data/processed_resumes.csv) | Cleaned, PII-redacted resumes (`2,481` rows × `5` columns, unchanged) |
| [data/resumes_with_skills.csv](./data/resumes_with_skills.csv) | Processed resumes with `extracted_skills` and `skill_count` (unchanged) |
| [data/candidate_matching_results.csv](./data/candidate_matching_results.csv) | Full resume–JD match table (`7,443` rows × `11` columns) |
| [data/job_descriptions/](./data/job_descriptions/) | 3 sample JD `.txt` files + `job_description_skills.csv` |
| [src/skill_extractor.py](./src/skill_extractor.py) | Reusable skill taxonomy (`129` skills, `7` categories), JD parser & unit tests |
| [src/matcher.py](./src/matcher.py) | Reusable TF-IDF + Cosine Similarity matcher, ranker, gap analyzer & unit tests |
| [notebooks/01_dataset_inspection.ipynb](./notebooks/01_dataset_inspection.ipynb) | Phase 1 inspection notebook (`14` cells, `0` error cells) |
| [notebooks/02_resume_text_preprocessing.ipynb](./notebooks/02_resume_text_preprocessing.ipynb) | Phase 2 preprocessing notebook (`14` cells, `0` error cells) |
| [notebooks/03_skill_extraction_and_jd_parsing.ipynb](./notebooks/03_skill_extraction_and_jd_parsing.ipynb) | Phase 3 skill extraction notebook (`16` cells, `0` error cells) |
| [notebooks/04_resume_jd_matching_and_ranking.ipynb](./notebooks/04_resume_jd_matching_and_ranking.ipynb) | Phase 4 matching, ranking & skill-gap notebook (`16` cells, `0` error cells) |
| [outputs/dataset_inspection_report.txt](./outputs/dataset_inspection_report.txt) | Phase 1 plain-text verification report |
| [outputs/text_preprocessing_report.txt](./outputs/text_preprocessing_report.txt) | Phase 2 plain-text verification report |
| [outputs/skill_extraction_report.txt](./outputs/skill_extraction_report.txt) | Phase 3 plain-text skill extraction report |
| [outputs/skill_frequency.csv](./outputs/skill_frequency.csv) | Frequency table of all `99` detected canonical skills |
| [outputs/candidate_ranking_results.csv](./outputs/candidate_ranking_results.csv) | Ranked candidate list per JD (`7,443` rows × `10` columns) |
| [outputs/skill_gap_analysis.csv](./outputs/skill_gap_analysis.csv) | Per-candidate required-skill gap table (`116,607` rows × `4` columns) |
| [outputs/resume_text_length_distribution.png](./outputs/resume_text_length_distribution.png) | Cleaned word-count and character-count distributions |
| [outputs/category_distribution_cleaned.png](./outputs/category_distribution_cleaned.png) | Category counts across all `24` categories (`n = 2,481`) |
| [outputs/top_skills_distribution.png](./outputs/top_skills_distribution.png) | Top 20 detected technical skills colored by category |
| [outputs/skills_by_resume_category.png](./outputs/skills_by_resume_category.png) | Average extracted skill count across all `24` resume categories |
| [outputs/top_candidates_by_job.png](./outputs/top_candidates_by_job.png) | Top 10 ranked candidates per sample JD |
| [outputs/score_breakdown_comparison.png](./outputs/score_breakdown_comparison.png) | Weighted score breakdown (text / required / preferred) for Top 5 per JD |
| [outputs/most_missing_required_skills.png](./outputs/most_missing_required_skills.png) | Top 10 most frequently missing required skills per JD |
| [outputs/text_similarity_distribution.png](./outputs/text_similarity_distribution.png) | TF-IDF cosine similarity score distribution across all resumes |

## Current Progress

- [x] Phase 1: Dataset acquisition (CSV only) & inspection
- [x] Phase 2: Resume text extraction, PII redaction & preprocessing
- [x] Phase 3: Technical job descriptions & skill extraction
- [x] Phase 4: TF-IDF + Cosine Similarity matching, ranking & skill-gap analysis

## Technologies Used

- Python 3.12
- Jupyter Notebook (`nbformat`, `nbclient`, `ipykernel`)
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

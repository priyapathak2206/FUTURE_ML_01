"""
Reusable resume–job description matching, scoring, ranking, and skill-gap module
for Task 3 (Resume Screening — Phase 4).

Composite Score Formula (all components scaled 0–100):
    composite_score = (0.50 * text_similarity_score)
                    + (0.40 * required_skill_match_score)
                    + (0.10 * preferred_skill_match_score)

IMPORTANT DISCLAIMER:
  These weights are experimental initial heuristics for educational decision-support
  and are NOT validated against real hiring outcomes. Scores depend on the resume
  corpus and skill taxonomy, and automated ranking is NOT a hiring recommendation.
  Human review is required before any real-world employment decision.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Experimental composite weights (sum to 1.0)
WEIGHT_TEXT_SIM = 0.50
WEIGHT_REQUIRED_SKILLS = 0.40
WEIGHT_PREFERRED_SKILLS = 0.10

# Symbol-safe token pattern preserving C++, C#, .NET, Node.js, CI/CD, SQL, etc.
TECH_TOKEN_PATTERN = r"(?u)(?:[A-Za-z][+#]+|\.[A-Za-z][A-Za-z0-9]*|[A-Za-z0-9]+(?:[+#/.-][A-Za-z0-9]+)*)"


def _safe_str(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val).strip()


def parse_skill_list(val: object) -> List[str]:
    """Convert comma-separated skill string (or iterable) into a deduplicated sorted list."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, str):
        items = [x.strip() for x in val.split(",") if x.strip()]
    else:
        items = [str(x).strip() for x in val if str(x).strip()]
    return sorted(set(items))


def build_tfidf_vectorizer(
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int | None = 30000,
) -> TfidfVectorizer:
    """
    Build a TfidfVectorizer tuned for technical resume/JD matching:
      - No aggressive stop-word removal so technical phrases/context stay intact.
      - Symbol-safe token pattern preserving C++, C#, .NET, Node.js, CI/CD, SQL.
      - sublinear_tf=True dampens repetition in very long resumes.
    """
    return TfidfVectorizer(
        lowercase=True,
        stop_words=None,
        token_pattern=TECH_TOKEN_PATTERN,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
    )


def compute_tfidf_cosine_scores(
    resume_texts: Sequence[str],
    jd_texts: Sequence[str],
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int | None = 30000,
) -> Tuple[np.ndarray, TfidfVectorizer]:
    """
    Vectorize resumes + job descriptions together and return the
    `(n_resumes, n_jds)` raw cosine similarity matrix in `[0.0, 1.0]`
    along with the fitted TfidfVectorizer.

    Handles empty resumes or empty JDs safely (empty strings yield similarity 0.0).
    """
    clean_resumes = [_safe_str(t) for t in resume_texts]
    clean_jds = [_safe_str(t) for t in jd_texts]
    corpus = clean_resumes + clean_jds

    # Handle degenerate all-empty corpus safely
    if not any(corpus):
        return np.zeros((len(clean_resumes), len(clean_jds)), dtype=float), build_tfidf_vectorizer(min_df=1, max_df=1.0)

    # Guard min_df for tiny unit-test corpora
    eff_min_df = min(min_df, max(1, sum(bool(t) for t in corpus)))
    vec = build_tfidf_vectorizer(min_df=eff_min_df, max_df=max_df, max_features=max_features)
    try:
        mat = vec.fit_transform(corpus)
    except ValueError:
        # e.g., when a tiny corpus yields no terms after pruning
        return np.zeros((len(clean_resumes), len(clean_jds)), dtype=float), vec

    n_resumes = len(clean_resumes)
    res_mat = mat[:n_resumes]
    jd_mat = mat[n_resumes:]
    sim_matrix = cosine_similarity(res_mat, jd_mat)
    # Clip minor floating-point overshoot to exact [0, 1]
    sim_matrix = np.clip(sim_matrix, 0.0, 1.0)
    return sim_matrix, vec


def compute_skill_overlap(
    candidate_skills: Iterable[str],
    target_skills: Iterable[str],
) -> Tuple[float, List[str], List[str]]:
    """
    Compute skill match percentage (0–100), matched skills, and missing skills.
    If target_skills is empty, returns (0.0, [], []).
    """
    cand_set = set(parse_skill_list(candidate_skills))
    targ_list = parse_skill_list(target_skills)
    if not targ_list:
        return 0.0, [], []

    matched = [s for s in targ_list if s in cand_set]
    missing = [s for s in targ_list if s not in cand_set]
    score = (len(matched) / len(targ_list)) * 100.0
    return score, matched, missing


def compute_composite_score(
    text_similarity_pct: float,
    required_skill_pct: float,
    preferred_skill_pct: float,
    w_text: float = WEIGHT_TEXT_SIM,
    w_req: float = WEIGHT_REQUIRED_SKILLS,
    w_pref: float = WEIGHT_PREFERRED_SKILLS,
) -> float:
    """Compute weighted composite score on a 0–100 scale."""
    total_w = w_text + w_req + w_pref
    if not math.isclose(total_w, 1.0, rel_tol=1e-6):
        raise ValueError(f"Weights must sum to 1.0, got {total_w}")
    score = (w_text * text_similarity_pct) + (w_req * required_skill_pct) + (w_pref * preferred_skill_pct)
    return float(np.clip(score, 0.0, 100.0))


def match_resumes_to_jds(
    resumes_df: pd.DataFrame,
    jds_df: pd.DataFrame,
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int | None = 30000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TfidfVectorizer]:
    """
    Match every resume against every job description and return:
      1. matching_df   -> `data/candidate_matching_results.csv`
      2. ranking_df    -> `outputs/candidate_ranking_results.csv`
      3. skill_gap_df  -> `outputs/skill_gap_analysis.csv`
      4. fitted vectorizer

    Deterministic tie-breaking order per job_title:
      1. composite_score (desc)
      2. required_skill_match_score (desc)
      3. text_similarity_score (desc)
      4. preferred_skill_match_score (desc)
      5. resume_id (asc)
    """
    sim_matrix, vec = compute_tfidf_cosine_scores(
        resumes_df["clean_resume_text"].tolist(),
        jds_df["full_text"].tolist(),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )

    match_rows = []
    gap_rows = []

    res_ids = resumes_df["ID"].tolist()
    res_cats = resumes_df["Category"].tolist()
    res_skills_all = [parse_skill_list(s) for s in resumes_df["extracted_skills"].tolist()]

    for j_idx, jd_row in enumerate(jds_df.itertuples(index=False)):
        job_title = str(jd_row.job_title)
        req_skills = parse_skill_list(jd_row.required_skills)
        pref_skills = parse_skill_list(jd_row.preferred_skills)

        for r_idx in range(len(resumes_df)):
            raw_sim = float(sim_matrix[r_idx, j_idx])
            text_sim_pct = raw_sim * 100.0

            req_pct, matched_req, missing_req = compute_skill_overlap(res_skills_all[r_idx], req_skills)
            pref_pct, matched_pref, _ = compute_skill_overlap(res_skills_all[r_idx], pref_skills)
            comp = compute_composite_score(text_sim_pct, req_pct, pref_pct)

            match_rows.append({
                "resume_id": res_ids[r_idx],
                "resume_category": res_cats[r_idx],
                "job_title": job_title,
                "raw_cosine_similarity": round(raw_sim, 6),
                "text_similarity_score": round(text_sim_pct, 2),
                "required_skill_match_score": round(req_pct, 2),
                "preferred_skill_match_score": round(pref_pct, 2),
                "composite_score": round(comp, 2),
                "matched_required_skills": ", ".join(matched_req),
                "missing_required_skills": ", ".join(missing_req),
                "matched_preferred_skills": ", ".join(matched_pref),
            })

            matched_req_set = set(matched_req)
            for req_skill in req_skills:
                gap_rows.append({
                    "job_title": job_title,
                    "resume_id": res_ids[r_idx],
                    "required_skill": req_skill,
                    "match_status": "Matched" if req_skill in matched_req_set else "Missing",
                })

    matching_df = pd.DataFrame(match_rows)
    skill_gap_df = pd.DataFrame(gap_rows)

    # Deterministic ranking separately per job_title
    ranked_parts = []
    for job_title, grp in matching_df.groupby("job_title", sort=True):
        sorted_grp = grp.sort_values(
            by=[
                "composite_score",
                "required_skill_match_score",
                "text_similarity_score",
                "preferred_skill_match_score",
                "resume_id",
            ],
            ascending=[False, False, False, False, True],
        ).copy()
        sorted_grp.insert(1, "rank", np.arange(1, len(sorted_grp) + 1, dtype=int))
        ranked_parts.append(
            sorted_grp[[
                "job_title",
                "rank",
                "resume_id",
                "resume_category",
                "composite_score",
                "text_similarity_score",
                "required_skill_match_score",
                "preferred_skill_match_score",
                "matched_required_skills",
                "missing_required_skills",
            ]]
        )

    ranking_df = pd.concat(ranked_parts, ignore_index=True)
    return matching_df, ranking_df, skill_gap_df, vec


def run_validation_tests() -> List[Dict[str, object]]:
    """Run deterministic unit tests for TF-IDF, cosine similarity, overlap, empty inputs, and ranking."""
    results: List[Dict[str, object]] = []

    def record(name: str, ok: bool, details: str):
        results.append({"Test": name, "Passed": bool(ok), "Details": details})

    # 1. TF-IDF vectorization preserves technical tokens
    vec = build_tfidf_vectorizer(min_df=1, max_df=1.0)
    vec.fit(["python sql c++ c# .net node.js ci/cd pandas"])
    vocab = set(vec.vocabulary_.keys())
    expected_tokens = {"python", "sql", "c++", "c#", ".net", "node.js", "ci/cd", "pandas"}
    missing_tok = sorted(expected_tokens - vocab)
    record(
        "TF-IDF vectorization & special tokens",
        len(missing_tok) == 0,
        f"vocab_size={len(vocab)}, missing={missing_tok}",
    )

    # 2. Cosine similarity (identical=1.0, disjoint=0.0)
    sims, _ = compute_tfidf_cosine_scores(
        ["python sql machine learning", "baking pastry chef oven"],
        ["python sql machine learning"],
        min_df=1,
        max_df=1.0,
    )
    ok_cos = math.isclose(sims[0, 0], 1.0, abs_tol=1e-6) and math.isclose(sims[1, 0], 0.0, abs_tol=1e-6)
    record("Cosine similarity exact bounds", ok_cos, f"identical={sims[0,0]:.4f}, disjoint={sims[1,0]:.4f}")

    # 3. Required-skill overlap & missing-skill identification
    req_pct, matched_req, missing_req = compute_skill_overlap(
        ["Python", "SQL", "Pandas"],
        ["Python", "SQL", "Docker", "Kubernetes"],
    )
    ok_req = (
        math.isclose(req_pct, 50.0, abs_tol=1e-6)
        and matched_req == ["Python", "SQL"]
        and missing_req == ["Docker", "Kubernetes"]
    )
    record("Required-skill overlap & missing skills", ok_req, f"score={req_pct:.1f}%, matched={matched_req}, missing={missing_req}")

    # 4. Preferred-skill calculation kept separate
    pref_pct, matched_pref, _ = compute_skill_overlap(["Docker", "Python"], ["Docker", "AWS"])
    comp = compute_composite_score(80.0, 50.0, 50.0)
    ok_pref = math.isclose(pref_pct, 50.0) and math.isclose(comp, 65.0)
    record("Preferred-skill & composite formula", ok_pref, f"pref={pref_pct:.1f}%, composite(80,50,50)={comp:.1f}")

    # 5. Empty resume & empty JD handling
    empty_req_pct, em1, em2 = compute_skill_overlap([], [])
    empty_sims, _ = compute_tfidf_cosine_scores(["", "python sql"], [""], min_df=1, max_df=1.0)
    ok_empty = (empty_req_pct == 0.0 and em1 == [] and em2 == [] and float(np.max(empty_sims)) == 0.0)
    record("Empty resume & JD inputs handled safely", ok_empty, f"empty_req_pct={empty_req_pct}, max_sim={float(np.max(empty_sims)):.4f}")

    # 6. Score ranges [0, 100], reproducible ranking & no duplicate (resume_id, job_title)
    toy_res = pd.DataFrame({
        "ID": [101, 102, 103],
        "Category": ["IT", "IT", "CHEF"],
        "clean_resume_text": ["python sql pandas", "python sql pandas", "cooking kitchen menu"],
        "extracted_skills": ["Pandas, Python, SQL", "Pandas, Python, SQL", ""],
    })
    toy_jds = pd.DataFrame({
        "job_title": ["Data Analyst"],
        "required_skills": ["Python, SQL, Tableau"],
        "preferred_skills": ["Pandas"],
        "full_text": ["python sql tableau pandas analytics"],
    })
    m1, r1, g1, _ = match_resumes_to_jds(toy_res, toy_jds, min_df=1, max_df=1.0)
    m2, r2, _, _ = match_resumes_to_jds(toy_res, toy_jds, min_df=1, max_df=1.0)
    in_range = (
        m1[["text_similarity_score", "required_skill_match_score", "preferred_skill_match_score", "composite_score"]]
        .ge(0.0).all().all()
        and m1[["text_similarity_score", "required_skill_match_score", "preferred_skill_match_score", "composite_score"]]
        .le(100.0).all().all()
    )
    reproducible = r1.equals(r2) and r1["resume_id"].tolist() == [101, 102, 103]  # tie broken by resume_id asc
    no_dups = int(m1.duplicated(subset=["resume_id", "job_title"]).sum()) == 0
    record("Score ranges [0, 100]", bool(in_range), "All component and composite scores within [0, 100]")
    record("Reproducible deterministic ranking & tie-break", reproducible, f"ranked_ids={r1['resume_id'].tolist()}")
    record("No duplicate (resume_id, job_title) pairs", no_dups, f"duplicates={int(m1.duplicated(subset=['resume_id','job_title']).sum())}")

    return results


if __name__ == "__main__":
    res = run_validation_tests()
    for r in res:
        print(f"[{'PASS' if r['Passed'] else 'FAIL'}] {r['Test']}: {r['Details']}")
    assert all(r["Passed"] for r in res), "Validation test failed!"
    print(f"\nAll {len(res)}/{len(res)} matcher validation tests PASSED.")

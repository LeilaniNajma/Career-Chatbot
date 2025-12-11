import os
import re
import ast
import pandas as pd
import base64
from io import BytesIO
import matplotlib.pyplot as plt
from collections import Counter
from difflib import get_close_matches

# Paths (expect files in data/clean/)
BASE_DATA = os.path.join("data", "clean")
CAREER_CSV = os.path.join(BASE_DATA, "clean_career_v4.csv")
JOBS_CSV   = os.path.join(BASE_DATA, "clean_jobs_v1.csv")
SKILLS_CSV = os.path.join(BASE_DATA, "clean_skills_v3.csv")

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------
# Safe CSV loader (flexible normalization)
# -------------------------
def safe_load(path):
    if not os.path.exists(path):
        print(f"[ERROR] Gagal load CSV {path} -> file tidak ditemukan")
        return None

    df = pd.read_csv(path)
    # normalize column names to lowercase
    df.columns = [c.lower().strip() for c in df.columns]

    # career dataset normalization
    if "clean_career" in os.path.basename(path) or "career" in os.path.basename(path):
        # ensure canonical + skills_norm
        if "career_canonical" not in df.columns:
            possible = [c for c in df.columns if "career" in c or "title" in c or "name" in c]
            if possible:
                df["career_canonical"] = df[possible[0]].astype(str)
            else:
                df["career_canonical"] = df.iloc[:, 0].astype(str)
        if "skills_norm" not in df.columns:
            df["skills_norm"] = ""
        df["career_canonical"] = df["career_canonical"].astype(str).str.lower().str.strip()
        df["skills_norm"] = df["skills_norm"].astype(str).str.strip()

    # jobs dataset normalization
    if "job" in os.path.basename(path) or "jobs" in os.path.basename(path):
        # job_title
        if "job_title" not in df.columns:
            for alt in ("title", "job", "position"):
                if alt in df.columns:
                    df["job_title"] = df[alt].astype(str)
                    break
            else:
                df["job_title"] = df.iloc[:, 0].astype(str)
        # company
        if "company" not in df.columns:
            df["company"] = df.get("employer", "")
        # location
        if "location" not in df.columns:
            df["location"] = df.get("job_location", "")
        # description
        if "job_description" not in df.columns:
            for alt in ("description", "summary"):
                if alt in df.columns:
                    df["job_description"] = df[alt].astype(str)
                    break
            else:
                df["job_description"] = ""
        # job_skills
        if "job_skills" not in df.columns:
            for alt in ("skills_norm", "skills", "required_skills"):
                if alt in df.columns:
                    df["job_skills"] = df[alt].astype(str)
                    break
            else:
                df["job_skills"] = ""
        # job_link
        if "job_link" not in df.columns:
            df["job_link"] = df.get("link", "")

        # job_id
        if "job_id" not in df.columns:
            df["job_id"] = df.index.astype(str)

        # normalize textual columns
        for col in ("job_title", "company", "location", "job_description", "job_skills", "job_link", "job_id"):
            if col in df.columns:
                df[col] = df[col].astype(str)

    return df


df_career = safe_load(CAREER_CSV)
df_jobs = safe_load(JOBS_CSV)
df_skills = safe_load(SKILLS_CSV)


# -------------------------
# utility: generate base64 chart
# -------------------------
def _chart_base64_from_counter(counter_items):
    if not counter_items:
        return ""
    titles, counts = zip(*counter_items)
    fig, ax = plt.subplots(figsize=(8, max(3, len(titles) * 0.5)))
    ax.barh(range(len(titles)), counts, align="center")
    ax.set_yticks(range(len(titles)))
    ax.set_yticklabels(titles)
    ax.invert_yaxis()
    ax.set_xlabel("Jumlah Lowongan")
    ax.set_title("Job Trends")
    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode("utf-8")


# -------------------------
# 1) job_skill_matcher
# -------------------------
def job_skill_matcher(skills: str, candidates: list = None, top_k=5):
    print("\n[ TOOL ] job_skill_matcher")
    if not skills or str(skills).strip() == "":
        return {"error": "Skills kosong"}

    enriched = []

    # use retriever candidates if provided
    if candidates:
        for j in candidates:
            jid = j.get("job_id") or j.get("id") or j.get("index") or j.get("doc_id")
            full = None

            # 1) match job_id
            if jid is not None and df_jobs is not None:
                if "job_id" in df_jobs.columns:
                    rows = df_jobs[df_jobs["job_id"].astype(str) == str(jid)]
                else:
                    rows = pd.DataFrame()

                if not rows.empty:
                    full = rows.iloc[0].to_dict()
                else:
                    try:
                        idx = int(jid)
                        if 0 <= idx < len(df_jobs):
                            full = df_jobs.iloc[idx].to_dict()
                    except Exception:
                        pass

            # 2) fallback match by title (FIXED)
            if full is None:
                title = j.get("job_title") or j.get("title") or ""
                if title and df_jobs is not None:
                    safe_title = re.escape(str(title).lower())
                    rows = df_jobs[
                        df_jobs["job_title"]
                        .str.lower()
                        .str.contains(safe_title, regex=False, na=False)
                    ]
                    if not rows.empty:
                        full = rows.iloc[0].to_dict()

            # 3) fallback minimal record
            if full is None:
                full = {
                    "job_id": j.get("job_id") or j.get("id") or "",
                    "job_title": j.get("job_title") or j.get("title") or "",
                    "company": j.get("company") or "",
                    "location": j.get("location") or "",
                    "job_description": j.get("description") or j.get("summary") or "",
                    "job_skills": j.get("job_skills") or j.get("skills") or "",
                    "job_link": j.get("job_link") or j.get("link") or ""
                }

            enriched.append(full)

    # fallback keyword match (IMPROVED — exact token match, no substring)
    if not enriched and df_jobs is not None:
        qterms = [t.strip() for t in re.split(r"[,\s]+", str(skills).lower()) if t.strip()]

        for _, row in df_jobs.iterrows():
            jt = str(row.get("job_title", "")).lower()
            jk = str(row.get("job_skills", "")).lower()

            # tokenize
            jt_tokens = set(re.split(r"[^a-zA-Z0-9]+", jt))
            jk_tokens = set(re.split(r"[^a-zA-Z0-9]+", jk))

            # exact match only
            if any(t in jt_tokens or t in jk_tokens for t in qterms):
                enriched.append(row.to_dict())
                if len(enriched) >= top_k:
                    break


    # build output
    out = []
    for full in enriched[:top_k]:
        out.append({
            "job_id": str(full.get("job_id", "")),
            "job_title": full.get("job_title", ""),
            "company": full.get("company", ""),
            "location": full.get("location", ""),
            "description": (full.get("job_description", "") or "")[:800],
            "required_skills": full.get("job_skills", "") or full.get("required_skills", "") or "",
            "job_link": full.get("job_link", "")
        })

    return {"jobs": out}

# -------------------------
# 2) job_trend_analyzer
# -------------------------
def job_trend_analyzer(user_skills="*", top_k=10):
    print("\n[ TOOL ] job_trend_analyzer")
    if df_jobs is None:
        return {"error": "Job dataset missing"}

    counter = Counter()
    if user_skills == "*" or not user_skills:
        for _, row in df_jobs.iterrows():
            counter[row.get("job_title", "Unknown Job")] += 1
    else:
        skills = [s.strip().lower() for s in str(user_skills).split(",") if s.strip()]
        for _, row in df_jobs.iterrows():
            job_sk = str(row.get("job_skills", "")).lower()
            jt = str(row.get("job_title", "")).lower()
            if any(s in job_sk or s in jt for s in skills):
                counter[row.get("job_title", "Unknown Job")] += 1

    top = counter.most_common(top_k)
    chart = _chart_base64_from_counter(top)
    return {"trend": top, "chart_base64": chart}


# -------------------------
# 3) skill_gap_analyzer (USING JOB DATASET ONLY)
# -------------------------

# Builtin fallback required sets (dipakai jika job tidak punya skills)
DATA_ANALYST_REQUIRED = {
    "python", "sql", "excel", "data visualization", "tableau", "power bi",
    "statistics", "probability", "critical thinking", "pandas", "numpy"
}
DATA_SCIENTIST_REQUIRED = {
    "python", "statistics", "machine learning", "deep learning", 
    "pandas", "numpy", "probability", "sql", "data visualization"
}

FALLBACK_SKILLS = {
    "data analyst": DATA_ANALYST_REQUIRED,
    "data scientist": DATA_SCIENTIST_REQUIRED
}


# -------------------------
# UTIL: clean_list
# -------------------------
def _clean_list(raw):
    """Split job_skills field dari dataset job."""
    if not raw:
        return set()
    items = re.split(r"[,\|;\/]", str(raw).lower())
    return set(i.strip() for i in items if i.strip())

# -------------------------
# UTIL GLOBAL: get_skill_dict
# -------------------------
def get_skill_dict():
    """
    Mengembalikan set skill unik dari dataset df_skills
    """
    global df_skills
    if df_skills is None:
        return set()

    skill_cols = [c for c in df_skills.columns if c.lower() in ["skill", "skills", "skill_name", "required_skill"]]
    if not skill_cols:
        return set()

    df_tmp = df_skills.rename(columns={skill_cols[0]: "skill"})

    import ast
    df_tmp["skill"] = df_tmp["skill"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    )

    if df_tmp["skill"].apply(lambda x: isinstance(x, list)).any():
        df_tmp = df_tmp.explode("skill")

    df_tmp["skill"] = df_tmp["skill"].astype(str).str.lower().str.strip()

    return set(df_tmp["skill"].unique())

# -------------------------
# 3) skill_gap_analyzer — FINAL FIXED VERSION
# -------------------------
def skill_gap_analyzer(target_career: str, user_skills: str):
    global df_skills, df_jobs  # akses dataset global

    print("\n[ TOOL ] skill_gap_analyzer")

    if df_jobs is None:
        return {"error": "Job dataset missing"}

    if df_skills is None:
        return {"error": "Skill dataset missing"}

    if not target_career:
        return {"error": "Target career kosong"}

    if not user_skills:
        return {"error": "User skills kosong"}

    # fallback skill sets lokal
    FALLBACK_SKILLS = {
        "data analyst": {"python", "sql", "excel", "data visualization", "tableau", "power bi",
                         "statistics", "probability", "critical thinking", "pandas", "numpy"},
        "data scientist": {"python", "statistics", "machine learning", "deep learning",
                           "pandas", "numpy", "probability", "sql", "data visualization"}
    }

    target = target_career.lower().strip()

    # ================= Normalisasi skill dataset =================
    skill_cols = [c for c in df_skills.columns if c.lower() in ["skill", "skills", "skill_name", "required_skill"]]
    df_skills_local = df_skills.rename(columns={skill_cols[0]: "skill"})

    df_skills_local["skill"] = df_skills_local["skill"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    )

    if df_skills_local["skill"].apply(lambda x: isinstance(x, list)).any():
        df_skills_local = df_skills_local.explode("skill")

    df_skills_local["skill"] = df_skills_local["skill"].astype(str).str.lower().str.strip()

    SKILL_DICT = set(df_skills_local["skill"].unique())

    # ================= Normalisasi user skills =================
    raw_user = set(
        s.strip().lower()
        for s in re.split(r"[,\s;/|]+", str(user_skills))
        if s.strip()
    )
    user = {u for u in raw_user if u in SKILL_DICT}

    # ================= Cari job terkait =================
    df_jobs["__title_lc"] = df_jobs["job_title"].astype(str).str.lower()
    matched_jobs = df_jobs[df_jobs["__title_lc"].str.contains(target)]

    if matched_jobs.empty:
        from difflib import get_close_matches
        all_titles = df_jobs["__title_lc"].tolist()
        close = get_close_matches(target, all_titles, n=5, cutoff=0.45)
        if close:
            matched_jobs = df_jobs[df_jobs["__title_lc"].isin(close)]

    canonical = target
    required = set()

    if matched_jobs.empty:
        for k, v in FALLBACK_SKILLS.items():
            if k in target:
                required = set(v)
                canonical = k
                break

        if not required:
            return {"error": f"Career '{target}' tidak ditemukan di dataset job."}

    else:
        for _, row in matched_jobs.iterrows():
            skills_from_col = set(re.split(r"[,\|;\/]", str(row.get("job_skills", "")).lower()))
            skills_from_col = {s.strip() for s in skills_from_col if s.strip() and s in SKILL_DICT}
            required |= skills_from_col

            if not skills_from_col:
                desc = str(row.get("job_description", "")).lower()
                for sk in SKILL_DICT:
                    if sk in desc:
                        required.add(sk)

        if not required:
            for k, v in FALLBACK_SKILLS.items():
                if k in target:
                    required = set(v)
                    canonical = k
                    break

    matched = sorted(required & user)
    missing = sorted(required - user)
    completion_rate = round(len(matched) / max(len(required), 1), 2)

    return {
        "target_career": canonical,
        "user_skills": sorted(user),
        "required_skills": sorted(required),
        "matched_skills": matched,
        "missing_skills": missing,
        "completion_rate": completion_rate
    }

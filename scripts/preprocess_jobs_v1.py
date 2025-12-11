import pandas as pd
import re
import os

# ===============================
# PATH
# ===============================
INPUT = "data/raw/linkedin_job_postings.csv"
OUTPUT = "data/clean/clean_jobs_v1.csv"

os.makedirs("data/clean", exist_ok=True)

print("Loading job dataset...")
df = pd.read_csv(INPUT)
print(f"Original rows: {len(df)}")

# ===============================
# 1. BASIC CLEAN
# ===============================
def clean_text(x):
    if pd.isna(x):
        return ""
    x = str(x).lower()
    x = re.sub(r"\s+", " ", x)
    return x.strip()

for col in df.columns:
    df[col] = df[col].apply(clean_text)

# ===============================
# 2. NORMALIZE JOB TITLE
# ===============================
def normalize_title(title):
    title = re.sub(r"\(.*?\)", "", title)
    title = re.sub(r"-.*", "", title)
    return title.strip()

df["job_title_norm"] = df["job_title"].apply(normalize_title)

# ===============================
# 3. LIGHT SKILL INFERENCE (RULE-BASED)
# ===============================
SKILL_MAP = {
    "engineer": ["programming", "problem solving", "system design"],
    "manager": ["leadership", "management", "communication"],
    "analyst": ["data analysis", "reporting", "critical thinking"],
    "teacher": ["teaching", "curriculum development", "mentoring"],
    "physician": ["clinical diagnosis", "patient care", "medical knowledge"],
    "security": ["risk assessment", "security operations", "incident response"],
    "coach": ["training", "communication", "team building"],
}

def infer_skills(title):
    skills = set()
    for key, vals in SKILL_MAP.items():
        if key in title:
            skills.update(vals)
    return " | ".join(sorted(skills))

df["skills_inferred"] = df["job_title_norm"].apply(infer_skills)

# ===============================
# 4. LOCATION CLEAN
# ===============================
df["location"] = (
    df["job_location"]
    .replace("", pd.NA)
    .fillna(df["search_city"] + ", " + df["search_country"])
)

# ===============================
# 5. JOB PROFILE ID
# ===============================
df["job_profile_id"] = (
    df["job_title_norm"]
    + "|"
    + df["company"]
    + "|"
    + df["location"]
)

# ===============================
# 6. COMBINED TEXT (RAG READY)
# ===============================
def build_job_text(row):
    return (
        f"job_title: {row['job_title_norm']}. "
        f"company: {row['company']}. "
        f"location: {row['location']}. "
        f"job_level: {row['job_level']}. "
        f"job_type: {row['job_type']}. "
        f"key_skills: {row['skills_inferred']}."
    )

df["combined_text"] = df.apply(build_job_text, axis=1)

# ===============================
# 7. DROP DUPLICATES
# ===============================
before = len(df)
df = df.drop_duplicates(subset=["combined_text"])
print(f"Removed duplicates: {before - len(df)}")

# ===============================
# 8. SAVE
# ===============================
df.to_csv(OUTPUT, index=False)
print(f"Clean job dataset saved: {OUTPUT}")
print(f"Final rows: {len(df)}")

import pandas as pd
import re
import os
import hashlib

# ============================================
# CONFIG
# ============================================
INPUT_PATH  = "data/clean/clean_career_v2.csv"
OUTPUT_PATH = "data/clean/clean_career_v4.csv"

os.makedirs("data/clean", exist_ok=True)

print(">> Loading career dataset (v2)...")
df = pd.read_csv(INPUT_PATH)
print(f">> Rows loaded: {len(df)}")

# ============================================
# 1. COLUMN NORMALIZATION
# ============================================
df.columns = df.columns.str.strip().str.lower()

REQUIRED = [
    "recommended_career",
    "education_level",
    "specialization",
    "skills",
    "skills_norm",
    "interests",
    "career_description"
]

for c in REQUIRED:
    if c not in df.columns:
        raise ValueError(f"Missing column: {c}")

# ============================================
# 2. SAFE CLEANING (NON-DESTRUCTIVE)
# ============================================
def clean_text(x):
    if pd.isna(x):
        return ""
    x = str(x).lower()
    x = re.sub(r"\s+", " ", x)
    return x.strip()

for col in REQUIRED:
    df[col] = df[col].apply(clean_text)

# ============================================
# 3. CAREER CANONICAL
# ============================================
def canonicalize(text):
    text = re.sub(r"[^a-z0-9 ]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["career_canonical"] = df["recommended_career"].apply(canonicalize)

# ============================================
# 4. CAREER DOMAIN (CONTROL SEMANTIC DRIFT)
# ============================================
DOMAIN_MAP = {
    "ai": "artificial intelligence",
    "machine learning": "artificial intelligence",
    "data": "data",
    "analyst": "data",
    "frontend": "web development",
    "backend": "web development",
    "web": "web development",
    "ui": "design",
    "ux": "design",
    "graphic": "design",
    "cyber": "cybersecurity",
    "security": "cybersecurity",
    "network": "cybersecurity",
    "finance": "finance",
    "account": "finance",
    "hr": "human resources",
    "consultant": "business",
    "teacher": "education",
    "professor": "education",
}

def infer_domain(row):
    text = f"{row['career_canonical']} {row['skills_norm']}"
    for k, v in DOMAIN_MAP.items():
        if k in text:
            return v
    return "general"

df["career_domain"] = df.apply(infer_domain, axis=1)

# ============================================
# 5. ANCHOR SKILLS (TOP SIGNAL)
# ============================================
def extract_anchor(skills_norm):
    skills = [s.strip() for s in skills_norm.split("|")]
    return " | ".join(skills[:3])

df["anchor_skills"] = df["skills_norm"].apply(extract_anchor)

# ============================================
# 6. COMBINED TEXT (v5 – SKILL-FIRST)
# ============================================
def build_combined_text(row):
    return (
        f"career role: {row['recommended_career']}. "
        f"career domain: {row['career_domain']}. "
        f"core skills: {row['anchor_skills']}. "
        f"all skills: {row['skills_norm']}. "
        f"education: {row['education_level']} in {row['specialization']}. "
        f"interests: {row['interests']}. "
        f"career description: {row['career_description']}."
    )

df["combined_text"] = df.apply(build_combined_text, axis=1)

# ============================================
# 7. PROFILE ID (SOFT DEDUP)
# ============================================
def make_profile_id(row):
    key = f"{row['career_canonical']}|{row['anchor_skills']}|{row['interests']}"
    return hashlib.md5(key.encode()).hexdigest()

df["career_profile_id"] = df.apply(make_profile_id, axis=1)

before = len(df)
df = df.drop_duplicates(subset="career_profile_id").reset_index(drop=True)
after = len(df)

print(f">> Removed duplicates: {before - after}")
print(f">> Final rows: {after}")

# ============================================
# 8. FINAL SAVE
# ============================================
FINAL_COLS = [
    "recommended_career",
    "career_canonical",
    "career_domain",
    "anchor_skills",
    "education_level",
    "specialization",
    "skills_norm",
    "interests",
    "career_description",
    "combined_text",
    "career_profile_id",
]

df = df[FINAL_COLS]
df.to_csv(OUTPUT_PATH, index=False)

print(f">> ✅ Career dataset v5 saved: {OUTPUT_PATH}")

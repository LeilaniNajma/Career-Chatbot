import pandas as pd
import os
import re
import json

RAW_PATH = "data/raw/skills_dataset.csv"
OUT_PATH = "data/clean/clean_skills_v3.csv"
META_PATH = "data/derived/meta_skills.json"

os.makedirs("data/clean", exist_ok=True)
os.makedirs("data/derived", exist_ok=True)

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r"[\x00-\x1F\x7F]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def collect_pattern_cols(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return cols

def preprocess_skills():
    print("Loading skills dataset...")
    df = pd.read_csv(RAW_PATH)

    print("🧹 Cleaning text columns...")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(clean_text)

    print("Rebuilding list columns from exploded format...")

    prereq_cols = collect_pattern_cols(df, "prerequisites/")
    comp_cols   = collect_pattern_cols(df, "complementary_skills/")
    industry_cols = collect_pattern_cols(df, "industry_usage/")

    def merge_list(row, cols):
        return [row[c] for c in cols if row.get(c, "") not in ["", "nan", "None"]]

    df["prerequisites_list"] = df.apply(lambda r: merge_list(r, prereq_cols), axis=1)
    df["complementary_list"] = df.apply(lambda r: merge_list(r, comp_cols), axis=1)
    df["industry_usage_list"] = df.apply(lambda r: merge_list(r, industry_cols), axis=1)

    print("Building combined_text...")
    def build_combined_text(row):
        return (
            f"Skill: {row.skill_name}. "
            f"Category: {row.category}. "
            f"Type: {row.skill_type}. "
            f"Difficulty level {row.difficulty_level}. "
            f"Learning time {row.learning_time_days} days. "
            f"Popularity score {row.popularity_score}. "
            f"Job demand score {row.job_demand_score}. "
            f"Salary impact {row.salary_impact_percent} percent. "
            f"Market trend: {row.market_trend}. "
            f"Certification available: {row.certification_available}. "
            f"Industries: {', '.join(row.industry_usage_list)}. "
            f"Prerequisites: {', '.join(row.prerequisites_list)}. "
            f"Complementary skills: {', '.join(row.complementary_list)}."
        )

    df["combined_text"] = df.apply(build_combined_text, axis=1)

    print("🗑 Removing duplicates...")
    df = df.drop_duplicates(subset=["skill_name"], keep="first")

    # Optional: drop exploded columns biar bersih
    df.drop(columns=prereq_cols + comp_cols + industry_cols, inplace=True)

    print("Saving cleaned dataset...")
    df.to_csv(OUT_PATH, index=False)

    json.dump({
        "rows_clean": len(df),
        "columns": df.columns.tolist()
    }, open(META_PATH, "w"), indent=2)

    print("Skills preprocessing v3 DONE")
    return df

if __name__ == "__main__":
    preprocess_skills()

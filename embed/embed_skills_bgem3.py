import pandas as pd
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

# ======================================================
# LOAD MODEL BGE-M3
# ======================================================
print("Loading BGE-M3 model ...")
model = SentenceTransformer("BAAI/bge-m3")

# ======================================================
# PATHS
# ======================================================
DATA_PATH = "data/clean/clean_skills.csv"
SAVE_PATH = "data/vectorstore/skills_vectors_bgem3.pkl"

os.makedirs("data/vectorstore", exist_ok=True)

# ======================================================
# LOAD DATASET
# ======================================================
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Columns:", df.columns.tolist())


# ======================================================
# CREATE COMBINED TEXT FOR EMBEDDING
# ======================================================
def make_combined(row):
    skill_name = str(row.get("skill_name", ""))
    category = str(row.get("category", ""))
    skill_type = str(row.get("skill_type", ""))
    difficulty = str(row.get("difficulty_level", ""))
    learning_time = str(row.get("learning_time_days", ""))
    popularity = str(row.get("popularity_score", ""))
    demand = str(row.get("job_demand_score", ""))
    salary = str(row.get("salary_impact_percent", ""))
    trend = str(row.get("market_trend", ""))
    cert = str(row.get("certification_available", ""))
    relevance = str(row.get("future_relevance_score", ""))
    resources = str(row.get("learning_resources_quality", ""))

    prerequisites = str(row.get("prerequisites_list", ""))
    complementary = str(row.get("complementary_list", ""))
    industries = str(row.get("industry_usage_list", ""))

    return (
        f"Skill: {skill_name}. "
        f"Category: {category}. Type: {skill_type}. Difficulty level: {difficulty}. "
        f"Learning time: {learning_time} days. Popularity score: {popularity}. "
        f"Job demand score: {demand}. Salary impact: {salary} percent. "
        f"Market trend: {trend}. Certification available: {cert}. "
        f"Future relevance score: {relevance}. Learning resource quality: {resources}. "
        f"Prerequisites: {prerequisites}. "
        f"Complementary skills: {complementary}. "
        f"Commonly used in industries: {industries}."
    )


print("Generating combined_text ...")
df["combined_text"] = df.apply(make_combined, axis=1)

texts = df["combined_text"].fillna("").tolist()
print(f"Total rows to embed: {len(texts)}")


# ======================================================
# EMBEDDING
# ======================================================
print("Encoding skills dataset with BGE-M3...")
embeddings = model.encode(
    texts,
    batch_size=32,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)


# ======================================================
# SAVE VECTORSTORE
# ======================================================
vectorstore = {
    "embeddings": embeddings,
    "metadata": df.to_dict(orient="records"),
}

with open(SAVE_PATH, "wb") as f:
    pickle.dump(vectorstore, f)

print(f"[OK] Skills embeddings saved → {SAVE_PATH}")

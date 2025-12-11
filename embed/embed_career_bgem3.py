import os
import pickle
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================
# CONFIG
# ============================================
DATA_PATH = "data/clean/clean_career_v4.csv"
SAVE_PATH = "data/vectorstore/career_vectors_bgem3.pkl"
MODEL_NAME = "BAAI/bge-m3"

os.makedirs("data/vectorstore", exist_ok=True)

# ============================================
# 1. LOAD DATASET
# ============================================
print(">> Loading clean career v4 dataset...")
df = pd.read_csv(DATA_PATH)

if "combined_text" not in df.columns:
    raise ValueError("Dataset must contain 'combined_text' column")

df["combined_text"] = df["combined_text"].fillna("").astype(str)
texts = df["combined_text"].tolist()

print(f">> Total career rows: {len(texts):,}")

# ============================================
# 2. LOAD MODEL
# ============================================
print(">> Loading BGE-M3 model...")
model = SentenceTransformer(MODEL_NAME)

# ============================================
# 3. CREATE EMBEDDINGS
# ============================================
print(">> Encoding career embeddings...")
embeddings = model.encode(
    texts,
    batch_size=64,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
).astype("float32")

print("Embedding shape:", embeddings.shape)

# ============================================
# 4. BUILD METADATA (SAFE)
# ============================================
metadata = []

for _, row in df.iterrows():
    metadata.append({
        "recommended_career": row.get("recommended_career"),
        "career_canonical": row.get("career_canonical"),
        "education_level": row.get("education_level"),
        "specialization": row.get("specialization"),
        "skills_norm": row.get("skills_norm"),
        "interests": row.get("interests"),
        "career_description": row.get("career_description"),
    })

# ============================================
# 5. SAVE VECTORSTORE
# ============================================
vectorstore = {
    "embeddings": embeddings,
    "metadata": metadata
}

with open(SAVE_PATH, "wb") as f:
    pickle.dump(vectorstore, f)

print("CAREER EMBEDDING v4 COMPLETED")
print(f"Saved to → {SAVE_PATH}")

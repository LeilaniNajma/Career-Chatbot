import os
import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer

# ============================================
# PATH
# ============================================
DATA_PATH = "data/clean/clean_skills_v3.csv"
SAVE_PATH = "data/vectorstore/skills_vectors_bgem3.pkl"

os.makedirs("data/vectorstore", exist_ok=True)

# ============================================
# 1. Load Dataset
# ============================================
print(">> Loading skills dataset...")
df = pd.read_csv(DATA_PATH)

if "combined_text" not in df.columns:
    raise ValueError("Dataset must contain 'combined_text'")

df["combined_text"] = df["combined_text"].fillna("").astype(str)
texts = df["combined_text"].tolist()

print(f">> Total skills: {len(texts):,}")

# ============================================
# 2. Load Embedding Model
# ============================================
print(">> Loading BGE-M3 model...")
model = SentenceTransformer("BAAI/bge-m3")

# ============================================
# 3. Create Embeddings
# ============================================
print(">> Encoding skills...")
embeddings = model.encode(
    texts,
    batch_size=64,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)

# ============================================
# 4. Save Vectorstore
# ============================================
vectorstore = {
    "embeddings": embeddings.astype("float32"),
    "metadata": df.to_dict(orient="records")
}

with open(SAVE_PATH, "wb") as f:
    pickle.dump(vectorstore, f)

print("SKILL EMBEDDING COMPLETED")
print(f"Saved to → {SAVE_PATH}")

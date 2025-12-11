import os
import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer

# ============================================
# CONFIG
# ============================================
DATA_PATH = "data/clean/clean_jobs_v1.csv"
SAVE_PATH = "data/vectorstore/jobs_vectors.pkl"
TARGET_ROWS = 50000
RANDOM_STATE = 42

os.makedirs("data/vectorstore", exist_ok=True)

# ============================================
# 1. Load Dataset
# ============================================
print(">> Loading jobs dataset...")
df = pd.read_csv(DATA_PATH)

if "combined_text" not in df.columns:
    raise ValueError("ERROR: Dataset must contain column 'combined_text'")

# kolom buat stratified
STRAT_COL = "job_title_norm"
if STRAT_COL not in df.columns:
    print(f">> WARNING: '{STRAT_COL}' not found, fallback to random sampling")
    df_sampled = df.sample(n=TARGET_ROWS, random_state=RANDOM_STATE)
else:
    df[STRAT_COL] = df[STRAT_COL].fillna("unknown")

    n_per_class = max(1, TARGET_ROWS // df[STRAT_COL].nunique())

    df_sampled = (
        df.groupby(STRAT_COL, group_keys=False)
        .apply(lambda x: x.sample(
            n=min(len(x), n_per_class),
            random_state=RANDOM_STATE
        ))
    )

    if len(df_sampled) > TARGET_ROWS:
        df_sampled = df_sampled.sample(
            n=TARGET_ROWS,
            random_state=RANDOM_STATE
        )

print(f">> Sampled rows: {len(df_sampled):,}")

# ============================================
# 2. Prepare Text
# ============================================
df_sampled["combined_text"] = (
    df_sampled["combined_text"].fillna("").astype(str)
)

texts = df_sampled["combined_text"].tolist()

# ============================================
# 3. Load Embedding Model
# ============================================
print(">> Loading embedding model (BAAI/bge-m3)...")
model = SentenceTransformer("BAAI/bge-m3")

# ============================================
# 4. Create Embeddings
# ============================================
print(">> Creating embeddings (50K only)...")
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print(">> Embedding shape:", embeddings.shape)

# ============================================
# 5. Save Vector Store
# ============================================
vectorstore = {
    "embeddings": embeddings.astype("float32"),
    "metadata": df_sampled.to_dict(orient="records")
}

with open(SAVE_PATH, "wb") as f:
    pickle.dump(vectorstore, f)

print("JOB EMBEDDING (50K) COMPLETED")
print(f"Saved to: {SAVE_PATH}")

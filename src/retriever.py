"""
retriever.py
- Provide retrieve(query) that returns a dict:
  {"jobs": [...], "skills": [...]}
- If vectorstore exists (data/vectorstore/jobs_vectors.pkl) use it.
- Else fallback to simple keyword search on df_jobs.
"""

import os
import re
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer

# local imports
from src.tools import safe_load

# DATA paths
BASE = os.path.join("data", "clean")
VSTORE = os.path.join("data", "vectorstore", "jobs_vectors.pkl")

# load df_jobs for fallback
DF_JOBS = safe_load(os.path.join(BASE, "clean_jobs_v1.csv"))

# try to load embedding model lazily
_MODEL = None
def _get_model():
    global _MODEL
    if _MODEL is None:
        try:
            print(">> Loading embedding model BGE-M3 (sentence-transformers)...")
            _MODEL = SentenceTransformer("BAAI/bge-m3")
        except Exception as e:
            print(f"[WARN] embedding model load failed: {e}")
            _MODEL = None
    return _MODEL

def _normalize(text: str):
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(t for t in text.split() if len(t) > 1)

def _embed(text: str):
    model = _get_model()
    if model is None:
        return None
    try:
        arr = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return arr[0]
    except Exception:
        return None

def retrieve(query: str, top_k=10):
    q = _normalize(query)
    # Attempt vectorstore search
    if os.path.exists(VSTORE):
        try:
            with open(VSTORE, "rb") as f:
                store = pickle.load(f)
            emb = _embed(q)
            if emb is None:
                raise RuntimeError("Embedding model not available")
            vectors = np.array(store["embeddings"]).astype("float32")
            scores = np.dot(vectors, emb)
            idx = np.argsort(scores)[::-1][:top_k]
            jobs = [store["metadata"][i] for i in idx]
            # also extract simple skills from query via token matching
            skills = [t for t in q.split() if t in {"python","sql","excel","tableau","powerbi","pandas","numpy","r"}]
            return {"jobs": jobs, "skills": skills}
        except Exception as e:
            print(f"[WARN] vectorstore search failed: {e}")

    # fallback: keyword match using DF_JOBS
    results = []
    if DF_JOBS is not None:
        terms = [t for t in q.split() if len(t) > 1][:6]
        for _, row in DF_JOBS.iterrows():
            jt = str(row.get("job_title", "")).lower()
            jk = str(row.get("job_skills", "")).lower()
            if any(t in jt or t in jk for t in terms):
                # return minimal metadata
                results.append({
                    "job_id": str(row.get("job_id", "") or row.name),
                    "job_title": row.get("job_title", ""),
                    "company": row.get("company", ""),
                    "location": row.get("location", ""),
                    "job_skills": row.get("job_skills", ""),
                    "job_link": row.get("job_link", "")
                })
                if len(results) >= top_k:
                    break
    # extract skills (very simple)
    skills = [t for t in q.split() if t in {"python","sql","excel","tableau","powerbi","pandas","numpy","r"}]
    return {"jobs": results, "skills": skills}

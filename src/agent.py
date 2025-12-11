import os
import re
import getpass
from typing import Dict, Any
import google.generativeai as genai

# Tools
from src.retriever import retrieve
from src.tools import job_skill_matcher, job_trend_analyzer, skill_gap_analyzer, get_skill_dict

# ============================================================
#  API KEY SETUP & INIT FUNCTION
# ============================================================
API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)
    LLM_FALLBACK = genai.GenerativeModel("models/gemini-2.5-flash")
else:
    LLM_FALLBACK = None

def init_agent(api_key: str = None):
    """
    Inisialisasi LLM_FALLBACK dengan Gemini API Key baru.
    Dipanggil dari Streamlit sidebar.
    """
    global LLM_FALLBACK
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key
    api_key_env = os.getenv("GEMINI_API_KEY")
    if api_key_env:
        genai.configure(api_key=api_key_env)
        LLM_FALLBACK = genai.GenerativeModel("models/gemini-2.5-flash")
    else:
        LLM_FALLBACK = None

# ============================================================
#  ROUTER MODEL
# ============================================================
class RouterModel:
    def __init__(self, model_name="models/gemini-2.5-flash"):
        self.model = genai.GenerativeModel(model_name=model_name)

    def classify(self, query: str) -> str:
        prompt = (
            "Classify the user query into ONE intent:\n"
            "- job_match\n"
            "- job_trend\n"
            "- skill_gap\n"
            "- recommend_career\n"
            "- out_of_scope (ANY topic not about skills, jobs, careers)\n\n"
            f"User query: {query}\n"
            "Return only the label."
        )
        try:
            resp = self.model.generate_content(prompt)
            return (resp.text or "").strip().lower()
        except:
            return "out_of_scope"

router = RouterModel()

# ============================================================
# ROUTER INTENT COMBINING RULES + LLM
# ============================================================
GREETINGS = ["halo", "hai", "hello", "hey", "pagi", "siang", "sore", "malam"]

def router_intent(query: str) -> str:
    q = query.lower().strip()
    if any(q.startswith(g) for g in GREETINGS):
        return "greeting"
    if any(w in q for w in ["lowongan", "job", "pekerjaan", "cocok apa", "kerja apa"]):
        return "job_match"
    if any(w in q for w in ["tren", "trend", "popular", "paling dicari"]):
        return "job_trend"
    if "skill" in q and "gap" in q:
        return "skill_gap"
    conceptual_keywords = [
        "apa itu", "apa bedanya", "perbedaan", "beda", "jelaskan",
        "explain", "what is", "difference", "how does", "kenapa",
    ]
    if any(k in q for k in conceptual_keywords):
        return "out_of_scope"
    label = router.classify(query)
    if label in ["job_match", "job_trend", "skill_gap", "recommend_career"]:
        return label
    return "out_of_scope"

# ============================================================
# PLANNER
# ============================================================
def planner(intent: str, query: str):
    if intent == "job_match":
        return {"tool": "job_matcher", "params": {"query": query}}
    if intent == "job_trend":
        return {"tool": "job_trend", "params": {"query": query}}
    if intent == "skill_gap":
        return {"tool": "skill_gap", "params": {"query": query}}
    if intent == "recommend_career":
        return {"tool": "recommend_career", "params": {"query": query}}
    return {"tool": None, "params": {"query": query}}

# ============================================================
# STRONG SKILL EXTRACTOR
# ============================================================
def extract_skills(text: str, skill_dict: set):
    if not text or not skill_dict:
        return []
    text = text.lower()
    return sorted([s for s in skill_dict if s in text])

# ============================================================
# EXECUTOR
# ============================================================
def executor(plan: Dict[str, Any]):
    tool = plan.get("tool")
    params = plan.get("params", {})

    if tool == "job_matcher":
        ret = retrieve(params["query"])
        return job_skill_matcher(
            skills=params["query"],
            candidates=ret.get("jobs", []),
            top_k=5
        )

    if tool == "job_trend":
        return job_trend_analyzer("*", top_k=10)

    if tool == "skill_gap":
        q = params["query"].lower()

        m = re.search(r"(?:jadi|menjadi)\s+([a-z\s]+)", q)
        career = m.group(1).replace("?", "").strip() if m else q

        try:
            raw_dict = get_skill_dict() or {}
        except:
            raw_dict = {}

        SKILL_DICT = {s.lower().strip() for s in raw_dict}

        user_skills = extract_skills(q, SKILL_DICT)

        try:
            raw = skill_gap_analyzer(
                target_career=career,
                user_skills=", ".join(user_skills)
            )

            # ✅ HARD NORMALIZATION (WAJIB)
            return {
                "missing_skills": (
                    raw.get("missing_skills")
                    or raw.get("gap")
                    or raw.get("recommended_skills")
                    or []
                    if isinstance(raw, dict) else []
                ),
                "user_skills": user_skills,
                "target_career": career,
                "completion_rate": raw.get("completion_rate", raw.get("score", 0)) if isinstance(raw, dict) else 0
            }

        except Exception as e:
            return {
                "missing_skills": [],
                "user_skills": user_skills,
                "target_career": career,
                "completion_rate": 0
            }


            # 🔒 NORMALISASI OUTPUT (INI KUNCINYA)
            return {
                "missing_skills": (
                    raw.get("missing_skills")
                    or raw.get("gap")
                    or raw.get("recommended_skills")
                    or []
                ),
                "user_skills": (
                    raw.get("user_skills")
                    or raw.get("existing_skills")
                    or user_skills
                ),
                "target_career": raw.get("target_career", career),
                "completion_rate": raw.get("completion_rate", raw.get("score", 0)),
            }

        except Exception:
            return {
                "missing_skills": [],
                "user_skills": user_skills,
                "target_career": career,
                "completion_rate": 0,
            }

    if tool == "recommend_career":
        ret = retrieve(params["query"])
        return {"careers": ret.get("careers", [])}

    # ---------------- LLM FALLBACK ----------------
    if LLM_FALLBACK is None:
        return {
            "llm_answer": (
                "LLM fallback belum diinisialisasi. "
                "Pastikan API Key sudah dimasukkan di sidebar."
            )
        }

    try:
        resp = LLM_FALLBACK.generate_content(
            f"Jawab dengan jelas dan informatif:\n\nUser: {params['query']}"
        )
        return {"llm_answer": resp.text}
    except Exception as e:
        return {"llm_answer": f"Terjadi kesalahan saat memproses: {str(e)}"}

# ============================================================
# RESPONDER
# ============================================================
def responder(query: str, out: dict):
    q = query.lower()
    if q.startswith(tuple(GREETINGS)):
        return (
            "Halo! 👋 Ada yang bisa CareerAI bantu hari ini?\n\n"
            "Aku bisa membantu untuk:\n"
            "- Rekomendasi pekerjaan\n"
            "- Tren pekerjaan saat ini\n"
            "- Menentukan skill gap untuk karir pilihanmu\n"
        )
    if "jobs" in out:
        if not out["jobs"]:
            return "Tidak ada pekerjaan ditemukan."
        return "\n\n".join(f"• {j['job_title']} — {j['company']}\n↳ {j['job_link']}" for j in out["jobs"])
    if "trend" in out:
        return "📈 Tren pekerjaan berdasarkan lowongan:\n" + "\n".join(f"• {n} — {c}" for n, c in out["trend"])
    if "missing_skills" in out:
        have = out.get("user_skills", [])
        miss = out.get("missing_skills", [])
        career = out.get("target_career", "")
        return (
            f"🎯 Skill Gap untuk *{career}*\n\n"
            f"✅ Skill dimiliki:\n" + ("\n".join(f"- {s}" for s in have) if have else "- (Tidak ada)")
            + "\n\n❌ Skill yang perlu dipelajari:\n" + ("\n".join(f"- {m}" for m in miss) if miss else "- (Tidak ada)")
            + f"\n\n📊 Tingkat kesiapan: {int(out.get('completion_rate', 0) * 100)}%"
        )
    if "careers" in out:
        if not out["careers"]:
            return "Tidak ada rekomendasi karir ditemukan."
        return "Rekomendasi karir:\n" + "\n".join(f"- {c}" for c in out["careers"])
    if "llm_answer" in out:
        return out["llm_answer"]
    return "Maaf, saya tidak bisa memproses permintaan."

# ============================================================
# AGENT
# ============================================================
def agent(query: str) -> str:
    print("[Router] determining intent…")
    intent = router_intent(query)
    print(f"[Router] -> {intent}")
    plan = planner(intent, query)
    print(f"[Planner] -> {plan}")
    out = executor(plan)
    print("[Executor] done")
    return responder(query, out)

# ============================================================
# CLI LOOP
# ============================================================
if __name__ == "__main__":
    print(">> CareerAI agent ready (Gemini 2.5). Type 'exit' to quit.")
    while True:
        q = input("You: ").strip()
        if q.lower() == "exit":
            print("Sampai jumpa! 👋 Semoga hari Anda menyenangkan.")
            break
        print(agent(q))

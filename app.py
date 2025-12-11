import streamlit as st
import re
from typing import Optional
from src.agent import agent
from PIL import Image
import os

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="CareerAI — Chatbot Rekomendasi Pekerjaan",
    page_icon="💼",
    layout="centered"
)

# =====
# CSS 
# =====
st.markdown("""
<style>

 /* ===============================
    Chat Container
 =============================== */
.chat-container { 
    max-height: 65vh; 
    overflow-y: auto; 
    padding: 1rem 0; 
    margin-bottom: 80px;
}

 /* ===============================
    Chat Bubble Rows
 =============================== */
.chat-row { 
    display: flex; 
    align-items: flex-start; 
    margin: 10px 0 !important;  
}

 /* ===============================
    Bubble Styles
 =============================== */
.chat-user { 
    background: #1e293b; 
    color: #e5e7eb; 
    padding: 10px 14px; 
    border-radius: 12px; 
    max-width: 85%; 
}

.chat-ai { 
    background: #0f172a; 
    color: #e5e7eb; 
    padding: 10px 14px; 
    border-radius: 12px; 
    max-width: 85%; 
    line-height: 1.15; 
}

 /* ===============================
    Skill List / Job Block (rapikan baris)
 =============================== */
.job-block { 
    margin: 0 !important;    
    padding: 0 !important;
    line-height: 1.1 !important;
}

.skill-item {
    margin: 0 !important;     
    padding: 0 !important;
    line-height: 1.1 !important;
}

.chat-ai ul, .chat-ai ol {
    margin: 0 !important;
    padding-left: 16px !important;
}

.chat-ai li {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.05 !important;
}

 /* ===============================
    Table Formatting
 =============================== */
.chat-ai table {
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0;
}

.chat-ai th, .chat-ai td {
    border: 1px solid #334155;
    padding: 6px 8px;
    text-align: left;
    font-size: 14px;
}

.chat-ai th {
    background: #1e293b;
    font-weight: 600;
}

.chat-ai tr:nth-child(even) {
    background: #0f1a2a;
}

 /* ===============================
    Icons
 =============================== */
.icon { 
    font-size: 22px; 
    margin-right: 10px; 
}

.icon-user { color: #38bdf8; }
.icon-ai   { color: #0ea5e9; }

 /* ===============================
    Header Title
 =============================== */
.header-title { 
    text-align: center; 
    margin-top: -20px; 
    margin-bottom: 10px; 
}

.header-title h1 { 
    font-size: 60px; 
    font-weight: 900; 
    color: #60a5fa; 
    margin-bottom: -12px; 
}

.header-title h2 { 
    font-size: 30px; 
    font-weight: 400; 
    color: #93c5fd; 
    margin-bottom: 20px; 
}

 /* ===============================
    Fixed Input Bar
 =============================== */
.fixed-input {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    background: #020617;
    border-top: 1px solid #1e293b;
    padding: 14px 0;
    z-index: 9999;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE INIT
# ==================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_chat" not in st.session_state:
    st.session_state.current_chat = []
if "last_skill" not in st.session_state:
    st.session_state.last_skill = None
if "show_chart" not in st.session_state:
    st.session_state.show_chart = False

# ==================================================
# SIDEBAR
# ==================================================
st.sidebar.header("🔐 Konfigurasi API Key")
api_key = st.sidebar.text_input("Masukkan Gemini API Key", type="password")
if api_key:
    from src.agent import init_agent  # import init_agent
    init_agent(api_key)

if st.sidebar.button("➕ New Chat"):
    st.session_state.current_chat = []
    st.session_state.last_skill = None
    st.session_state.show_chart = False

st.sidebar.markdown("### 🕘 Riwayat Chat")
if st.session_state.chat_history:
    for i, _ in enumerate(st.session_state.chat_history):
        st.sidebar.markdown(f"- Chat {i+1}")
else:
    st.sidebar.caption("Belum ada riwayat chat.")

# ==================================================
# SKILL DETECTOR
# ==================================================
def extract_skill(text: str) -> Optional[str]:
    m = re.search(r"(skill|punya skill)\s+([a-zA-Z]+)", text.lower())
    return m.group(2) if m else None

# ==================================================
# TREND CHART
# ==================================================
def show_job_trend_chart():
    chart_path = "plots/job_trend_chart.png"
    if os.path.exists(chart_path):
        img = Image.open(chart_path)
        st.image(img, caption="Tren Pekerjaan Saat Ini", use_column_width=700)
    else:
        st.warning("Chart tren pekerjaan tidak ditemukan di plots/job_trend_chart.png")

# ==================================================
# HEADER
# ==================================================
st.markdown("""
<div class='header-title'>
    <h1>Career AI 💼</h1>
    <h2>Chatbot Rekomendasi Pekerjaan</h2>
</div>
""", unsafe_allow_html=True)

# ==================================================
# CHAT DISPLAY
# ==================================================
st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
for role, msg in st.session_state.current_chat:
    if role == "user":
        st.markdown(f"""
        <div class="chat-row">
            <div class="icon icon-user">👤</div>
            <div class="chat-user">{msg}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        formatted = "<br>".join(
            f"<div class='job-block'>{line}</div>"
            for line in msg.split("\n") if line.strip()
        )
        st.markdown(f"""
        <div class="chat-row">
            <div class="icon icon-ai">🤖</div>
            <div class="chat-ai">{formatted}</div>
        </div>
        """, unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.show_chart:
    show_job_trend_chart()

# ===============
# QUICK EXAMPLES
# ===============
if len(st.session_state.current_chat) == 0:
    st.markdown("### ⚡ Rekomendasi Cepat")
    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("💻 Pekerjaan Skill Python"):
            q = "Aku punya skill python. Pekerjaan yang cocok apa?"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.session_state.last_skill = "python"
            st.session_state.show_chart = False
            st.rerun()

    with c2:
        if st.button("📈 Tren Saat Ini"):
            q = "Tren saat ini"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.session_state.last_skill = None
            st.session_state.show_chart = True
            st.rerun()

    with c3:
        if st.button("🎯 Skill Gap Data Scientist"):
            q = "Aku punya skill python. Apa skill gap untuk menjadi data scientist?"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.session_state.last_skill = "python"
            st.session_state.show_chart = False
            st.rerun()

# ======
# INPUT 
# ======
st.markdown("<div class='fixed-input'>", unsafe_allow_html=True)
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input(
        "Tanyakan sesuatu…",
        key="chat_input",
        label_visibility="collapsed"
    )
    send = st.form_submit_button("Kirim")
st.markdown("</div>", unsafe_allow_html=True)

if send and user_input.strip():
    st.session_state.current_chat.append(("user", user_input))
    skill = extract_skill(user_input)
    if skill:
        st.session_state.last_skill = skill
    ans = agent(user_input)
    st.session_state.current_chat.append(("assistant", ans))
    st.session_state.chat_history.append(st.session_state.current_chat.copy())
    st.session_state.show_chart = ("tren" in user_input.lower())
    st.rerun()

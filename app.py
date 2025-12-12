import streamlit as st
import re
from typing import Optional
from src.agent import agent
from PIL import Image
import os
import matplotlib.pyplot as plt

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="CareerAI — Chatbot Rekomendasi Pekerjaan",
    page_icon="💼",
    layout="wide"
)

# ===============
# GLOBAL CSS 
# ===============
st.markdown("""
<style>

/* GLOBAL BACKGROUND */
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0b0f24, #111936, #1a2551) !important;
    color: white;
}

/* ---------------------- SIDEBAR ---------------------- */
[data-testid="stSidebar"] {
    background: #0d1021 !important;
    padding: 25px 18px !important;
    border-right: 1px solid #1c2440;
}

/* Logo Bulat “CA” */
.sidebar-logo-circle {
    width: 70px;
    height: 70px;
    background: #3b82f6;
    color: white;
    border-radius: 50%;
    font-weight: 700;
    font-size: 28px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: auto;
    margin-top: 10px;
    margin-bottom: 10px;
}

/* Sidebar Title */
.sidebar-title {
    text-align: center;
    font-size: 22px;
    font-weight: 700;
    color: #ffffff;
    margin-top: 8px;
}

.sidebar-sub {
    text-align: center;
    color: #9cb8ff;
    font-size: 13px;
    margin-bottom: 28px;
}

/* Tombol New Chat */
.stSidebar button {
    background: linear-gradient(135deg, #6d6ff8, #355dff) !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 10px 0 !important;
    border: none !important;
}

.stSidebar button:hover {
    opacity: 0.92 !important;
}

/* ---------------------- HEADER ---------------------- */

.header-block {
    padding: 40px 20px;
    margin-top: -20px;
}

.header-title-t1 {
    font-size: 42px;
    font-weight: 900;
    color: #ffffff;
}

.header-title-t2 {
    font-size: 20px;
    color: #bcd4ff;
    margin-top: -8px;
}

/* ---------------------- QUICK CARDS ---------------------- */
.quick-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.09);
    padding: 18px;
    border-radius: 18px;
    text-align: left;
    transition: 0.2s;
}

.quick-card:hover {
    background: rgba(255,255,255,0.13);
    cursor: pointer;
}

/* Icon */
.quick-icon {
    font-size: 30px;
    margin-bottom: 4px;
}

/* Title */
.quick-title {
    font-size: 18px;
    font-weight: 700;
}

/* Subtitle */
.quick-sub {
    font-size: 14px;
    opacity: 0.7;
}

/* ---------------------- CHAT BUBBLES ---------------------- */

.chat-container { 
    max-height: 65vh; 
    overflow-y: auto; 
    padding: 1rem 0; 
    margin-bottom: 80px;
}

.chat-row { 
    display: flex; 
    align-items: flex-start; 
    margin: 12px 0 !important;  
}

.chat-user { 
    background: #1e293b; 
    color: #e5e7eb; 
    padding: 12px 16px; 
    border-radius: 12px; 
    max-width: 85%; 
    font-size: 15px;
}

.chat-ai { 
    background: #0f172a; 
    color: #e5e7eb; 
    padding: 12px 16px; 
    border-radius: 12px; 
    max-width: 85%; 
    line-height: 1.25; 
    font-size: 15px;
}

/* ---------------------- INPUT FIELD ---------------------- */
.fixed-input {
    position: fixed;
    bottom: 0;
    left: 50%;
    transform: translateX(-50%);
    width: 95%;
    background: #020617;
    border-top: 1px solid #1e293b;
    padding: 16px 0;
    z-index: 9999;
    box-shadow: 0px -2px 12px rgba(96,165,250,0.25);
    border-radius: 12px 12px 0 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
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
st.sidebar.markdown("<div class='sidebar-logo-circle'>CA</div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='sidebar-title'>Career AI</div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='sidebar-sub'>Career recommendation</div>", unsafe_allow_html=True)

st.sidebar.header("🔐 Konfigurasi API Key")
api_key = st.sidebar.text_input("Masukkan Gemini API Key", type="password")

if api_key:
    from src.agent import init_agent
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
    jobs = [
        "customer service representative",
        "store manager",
        "assistant manager",
        "shift manager",
        "lead sales associate-ft",
        "first year tax professional",
        "registered nurse",
        "host",
        "hourly supervisor & training",
        "account executive"
    ]
    values = [6200, 5200, 4500, 3900, 3600, 3100, 2900, 2700, 2600, 2400]

    st.markdown("""
        <style>
        .chart-wrapper {
            transform: scale(0.55);       
            transform-origin: top center; 
            margin: 0 auto;
            width: fit-content;
        }
        </style>
    """, unsafe_allow_html=True)
    st.markdown("<div class='chart-wrapper'>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(5, 3.2))  

    ax.bar(jobs, values)
    ax.set_title("Top Job Trends", fontsize=10, fontweight="bold")
    ax.set_ylabel("Jumlah Lowongan", fontsize=9)

    plt.xticks(fontsize=7, rotation=50, ha="right")
    plt.yticks(fontsize=7)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("</div>", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================
st.markdown("""
<div class="header-block">
    <div class="header-title-t1">Career AI</div>
    <div class="header-title-t2">Chatbot Rekomendasi Pekerjaan</div>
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
# QUICK CARDS 
# ===============
if len(st.session_state.current_chat) == 0:

    st.markdown("### ⚡ Rekomendasi Cepat")
    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button(" ", key="card1"):
            q = "Aku punya skill python. Pekerjaan yang cocok apa?"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.rerun()

        st.markdown("""
        <div class="quick-card">
            <div class="quick-icon">💻</div>
            <div class="quick-title">Pekerjaan</div>
            <div class="quick-sub">Skill Python</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        if st.button(" ", key="card2"):
            q = "Tren saat ini"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.session_state.show_chart = True
            st.rerun()

        st.markdown("""
        <div class="quick-card">
            <div class="quick-icon">📈</div>
            <div class="quick-title">Tren</div>
            <div class="quick-sub">Saat Ini</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        if st.button(" ", key="card3"):
            q = "Aku punya skill python. Apa skill gap untuk menjadi data scientist?"
            st.session_state.current_chat.append(("user", q))
            ans = agent(q)
            st.session_state.current_chat.append(("assistant", ans))
            st.rerun()

        st.markdown("""
        <div class="quick-card">
            <div class="quick-icon">🎯</div>
            <div class="quick-title">Skill Gap</div>
            <div class="quick-sub">Data Scientist</div>
        </div>
        """, unsafe_allow_html=True)


# ====================
# INPUT FIELD 
# ====================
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

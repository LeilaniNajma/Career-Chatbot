# CareerAI — Job Recommendation Chatbot

CareerAI adalah chatbot berbasis Large Language Model (LLM) yang memberikan rekomendasi pekerjaan, 
analisis tren pekerjaan, serta analisis skill gap berdasarkan skill pengguna.

Project ini dikembangkan sebagai **Final Project Studi Independen Celerates**.

---

## Fitur Utama
- Rekomendasi pekerjaan berdasarkan skill
- Analisis tren pekerjaan
- Analisis skill gap untuk karir tertentu
- Semantic search menggunakan embedding (Sentence Transformers)
- Fallback keyword search jika vectorstore tidak tersedia

---

## Tech Stack
- Python
- Streamlit
- Google Gemini API
- Sentence Transformers (BGE-M3)
- FAISS / Vector Similarity
- Pandas, NumPy

---

## Dataset & Vectorstore (PENTING)

Dataset dan file vectorstore **tidak disimpan di GitHub** karena ukuran file besar 
(>100MB) dan batasan GitHub.

Semua file data disimpan di **Google Drive** dan perlu diunduh secara manual 
sebelum menjalankan aplikasi.

---

## Download Data

**Google Drive Folder (Public):**  
https://drive.google.com/drive/folders/1jQ5D0rtuH1RpjBHanBEBWYnidSiHOiik?usp=sharing

Di dalam Google Drive terdapat **2 file ZIP**:
- `clean.zip`
- `vectorstore.zip`

---

## Struktur Folder (WAJIB)

Setelah ZIP di-extract, pastikan struktur folder seperti berikut:

data/
├── clean/
│ ├── clean_jobs_v1.csv
│ ├── clean_skills_v3.csv
│ └── clean_career_v4.csv
├── vectorstore/
│ ├── jobs_vectors.pkl
│ ├── skills_vectors_bgem3.pkl
│ └── career_vectors_bgem3.pkl

Nama folder dan file **harus sama persis** karena dipanggil langsung oleh kode.

---

## Menjalankan Aplikasi (Local)

1. Clone repository
```bash
git clone https://github.com/LeilaniNajma/Career-Chatbot.git
cd Career-Chatbot
Install dependencies

bash
Copy code
pip install -r requirements.txt
Pastikan folder data/ sudah berisi dataset & vectorstore

Jalankan Streamlit

bash
Copy code
streamlit run app.py

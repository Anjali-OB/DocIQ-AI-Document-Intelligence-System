# 🧠 DocIQ — AI Document Intelligence System

DocIQ is an advanced AI-powered document analysis system built using Streamlit, Groq LLM, and FAISS.

It allows users to upload PDF or DOCX files and perform:

- 💬 Q&A (RAG-based)
- 📋 Summary generation
- 💡 Insights extraction
- 🃏 Flashcards
- 🧪 Quiz generation
- 📖 Glossary
- 💻 Code & formula extraction
- 📝 Study notes
- 🗺 Mind map generation

---

## 🚀 Tech Stack

- Streamlit (Frontend + App)
- Groq API (LLM - LLaMA 3)
- FAISS (Vector Search)
- Sentence Transformers (Embeddings)
- PyPDF2 & python-docx (Parsing)

---

## 📦 Installation

pip install -r requirements.txt

🔑 Setup API Key
Go to: https://console.groq.com
Create a FREE API key
Add it in .env file:
    GROQ_API_KEY=your_api_key_here

▶️ Run the App
streamlit run streamlit_app.py  

🌐 Features
Upload PDF/DOCX
Chunking + Embedding
FAISS-based retrieval
LLM-powered responses
Multi-feature document intelligence
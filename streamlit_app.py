"""
╔══════════════════════════════════════════════════════════════════╗
║     DocIQ  —  AI Document Intelligence System  v3.0             ║
║     RAG · Q&A · Summary · Quiz · Flashcards · Glossary          ║
║     Code Extractor · Study Notes · Mind Map                     ║
╚══════════════════════════════════════════════════════════════════╝

Install:
  pip install streamlit groq sentence-transformers faiss-cpu
          PyPDF2 python-docx python-dotenv numpy

Free Groq API key (no credit card): https://console.groq.com
Run:  streamlit run streamlit_app.py
"""

import os, re, io, json
import numpy as np
import streamlit as st
import PyPDF2
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

try:
    import faiss
except ImportError:
    st.error("Run: pip install faiss-cpu"); st.stop()

try:
    from groq import Groq
except ImportError:
    st.error("Run: pip install groq"); st.stop()

try:
    from docx import Document as DocxDocument
    DOCX_OK = True
except ImportError:
    DOCX_OK = False

# ── Config ──────────────────────────────────────────────────────
load_dotenv()
EMBED_MODEL   = "all-MiniLM-L6-v2"
GROQ_MODEL    = "llama-3.1-8b-instant"
CHUNK_SIZE    = 600
CHUNK_OVERLAP = 120
TOP_K         = 6

# ── Page config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="DocIQ — AI Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root{
  --bg:#080b12;--s1:#0f1320;--s2:#151a2a;--s3:#1c2235;
  --bdr:#232840;--bdr2:#2e3555;
  --gold:#f0b429;--gold2:#ffd97d;
  --teal:#00d4b1;--teal2:#00f5d4;
  --violet:#7c6ff7;--violet2:#a89afa;
  --rose:#f06292;
  --text:#e2e8f8;--muted:#5a6480;--muted2:#8892aa;
  --r:10px;--rl:18px;
}
html,body,.stApp{background:var(--bg)!important;color:var(--text)!important;font-family:'Inter',sans-serif!important}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:1.8rem 2.2rem 4rem!important;max-width:1280px!important}

section[data-testid="stSidebar"]{background:var(--s1)!important;border-right:1px solid var(--bdr)}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div{color:var(--text)!important}

.hero{display:flex;align-items:center;gap:14px;margin-bottom:2rem;padding-bottom:1.2rem;border-bottom:1px solid var(--bdr)}
.hero-icon{font-size:2.4rem;filter:drop-shadow(0 0 16px #00d4b180)}
.hero-title{font-family:'Syne',sans-serif;font-size:1.9rem;font-weight:800;
  background:linear-gradient(135deg,var(--teal2),var(--violet2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;line-height:1.1}
.hero-sub{font-size:.8rem;color:var(--muted2);margin-top:4px}

.card{background:var(--s2);border:1px solid var(--bdr);border-radius:var(--rl);padding:1.4rem 1.6rem;margin-bottom:1rem}
.card-teal{border-left:3px solid var(--teal)}
.card-gold{border-left:3px solid var(--gold)}
.card-violet{border-left:3px solid var(--violet)}
.card-rose{border-left:3px solid var(--rose)}

.stats{display:flex;gap:.8rem;flex-wrap:wrap;margin:1rem 0}
.stat{flex:1;min-width:85px;background:var(--s3);border:1px solid var(--bdr);border-radius:var(--r);padding:.7rem .9rem;text-align:center}
.sv{font-family:'JetBrains Mono',monospace;font-size:1.35rem;font-weight:600;color:var(--teal)}
.sk{font-size:.67rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-top:2px}

.chat-wrap{display:flex;flex-direction:column;gap:.9rem;margin-top:.8rem}
.bubble{max-width:82%;padding:.85rem 1.1rem;border-radius:14px;line-height:1.65;font-size:.92rem;animation:bi .2s ease}
@keyframes bi{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.b-user{align-self:flex-end;background:linear-gradient(135deg,#1a3058,#162540);border:1px solid #2a4878;color:#c8deff}
.b-ai{align-self:flex-start;background:var(--s3);border:1px solid var(--bdr2);color:var(--text)}
.blabel{font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;margin-bottom:4px}
.bl-u{color:#5b8fd6}.bl-a{color:var(--teal)}
.chips{display:flex;gap:5px;flex-wrap:wrap;margin-top:8px}
.chip{background:var(--s2);border:1px solid var(--bdr);border-radius:20px;padding:2px 9px;font-size:.68rem;color:var(--muted);font-family:'JetBrains Mono',monospace}

.shdr{font-family:'Syne',sans-serif;font-size:1.15rem;font-weight:700;color:var(--gold2);margin-bottom:.8rem;display:flex;align-items:center;gap:8px}

.bitem{display:flex;gap:10px;padding:.55rem 0;border-bottom:1px solid var(--bdr);font-size:.9rem;line-height:1.6;align-items:flex-start}
.bitem:last-child{border-bottom:none}
.bdot{width:7px;height:7px;border-radius:50%;margin-top:8px;flex-shrink:0}
.dt{background:var(--teal)}.dv{background:var(--violet)}.dg{background:var(--gold)}.dr{background:var(--rose)}

.fc-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:.9rem;margin-top:.8rem}
.fc{background:var(--s3);border:1px solid var(--bdr2);border-radius:var(--r);padding:1rem 1.1rem}
.fc-q{font-size:.82rem;font-weight:600;color:var(--violet2);margin-bottom:.5rem}
.fc-a{font-size:.87rem;color:var(--muted2);line-height:1.55}

.quiz-q{background:var(--s3);border:1px solid var(--bdr2);border-radius:var(--r);padding:1rem 1.2rem;margin-bottom:.8rem}
.quiz-n{font-size:.7rem;color:var(--teal);font-weight:700;text-transform:uppercase;margin-bottom:.4rem}
.quiz-t{font-size:.95rem;font-weight:500;margin-bottom:.7rem}
.quiz-o{font-size:.87rem;color:var(--muted2);padding:.22rem 0}
.quiz-a{font-size:.82rem;color:var(--gold2);margin-top:.5rem;font-weight:500}

.gterm{font-family:'JetBrains Mono',monospace;font-size:.85rem;color:var(--teal2);font-weight:600}
.gdef{font-size:.88rem;color:var(--muted2);margin:.2rem 0 .6rem 0;line-height:1.5}

.codebox{background:#0a0d16;border:1px solid var(--bdr2);border-radius:var(--r);padding:1rem 1.2rem;
  font-family:'JetBrains Mono',monospace;font-size:.82rem;color:#a8e6cf;overflow-x:auto;white-space:pre-wrap;margin:.6rem 0}

.stTextInput>div>div>input,
.stTextArea>div>div>textarea{background:var(--s3)!important;border:1px solid var(--bdr)!important;border-radius:var(--r)!important;color:var(--text)!important;font-family:'Inter',sans-serif!important}
.stTextInput>div>div>input:focus,.stTextArea>div>div>textarea:focus{border-color:var(--teal)!important;box-shadow:0 0 0 2px rgba(0,212,177,.12)!important}

.stButton>button{background:linear-gradient(135deg,#007a69,var(--teal))!important;color:#080b12!important;font-weight:700!important;border:none!important;border-radius:var(--r)!important;font-family:'Inter',sans-serif!important;transition:all .2s!important}
.stButton>button:hover{filter:brightness(1.1)!important;transform:translateY(-1px)!important}

.stFileUploader>div{background:var(--s3)!important;border:2px dashed var(--bdr)!important;border-radius:var(--rl)!important}
.stFileUploader>div:hover{border-color:var(--teal)!important}

.stTabs [data-baseweb="tab-list"]{background:var(--s2)!important;border-radius:var(--r)!important;gap:3px}
.stTabs [data-baseweb="tab"]{color:var(--muted2)!important;border-radius:var(--r)!important;font-size:.82rem!important}
.stTabs [aria-selected="true"]{color:var(--text)!important;background:var(--s3)!important}

.stSelectbox>div>div{background:var(--s3)!important;border:1px solid var(--bdr)!important;border-radius:var(--r)!important}
.stSpinner>div{border-top-color:var(--teal)!important}
.stAlert{border-radius:var(--r)!important}
.stDownloadButton>button{background:var(--s3)!important;color:var(--teal)!important;border:1px solid var(--teal)!important;border-radius:var(--r)!important;font-size:.85rem!important}

::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--bdr2);border-radius:3px}
hr{border-color:var(--bdr)!important;margin:1.2rem 0!important}

.docbox{background:var(--s3);border:1px solid var(--bdr2);border-radius:var(--r);padding:.8rem 1rem;margin:.5rem 0}
.docbox-name{color:var(--gold2);font-size:.88rem;font-weight:600;word-break:break-all;margin-top:3px}
.docbox-meta{color:var(--teal);font-size:.72rem;margin-top:5px}
</style>
""", unsafe_allow_html=True)


# ── Session state ────────────────────────────────────────────────
_defaults = dict(
    chat_history=[], faiss_index=None, chunks=[], doc_text="",
    doc_name="", doc_pages=0, doc_words=0,
    summary="", insights="", flashcards="", quiz="",
    glossary="", code_snippets="", study_notes="", mindmap="",
)
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Models ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embed():
    return SentenceTransformer(EMBED_MODEL)


def make_client(key):
    return Groq(api_key=key)


# ── Extraction ───────────────────────────────────────────────────
def extract_pdf(file):
    reader = PyPDF2.PdfReader(file)
    pages = [p.extract_text() or "" for p in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip()), len(reader.pages)


def extract_docx(file):
    if not DOCX_OK:
        st.error("Run: pip install python-docx"); st.stop()
    doc = DocxDocument(file)
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                paras.append(row_text)
    text  = "\n\n".join(paras)
    pages = max(1, len(text) // 3000)
    return text, pages


def process_file(uploaded):
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        return extract_pdf(uploaded)
    elif name.endswith(".docx"):
        return extract_docx(uploaded)
    else:
        st.error("Unsupported format."); st.stop()


# ── Chunking ────────────────────────────────────────────────────
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    paragraphs = re.split(r"\n{2,}", text)
    chunks, cur = [], ""
    for para in paragraphs:
        para = para.strip()
        if not para: continue
        if len(cur) + len(para) < size:
            cur += (" " if cur else "") + para
        else:
            if cur: chunks.append(cur.strip())
            words = cur.split()
            ov = " ".join(words[max(0, len(words)-overlap//6):])
            cur = (ov + " " + para).strip() if ov else para
    if cur.strip(): chunks.append(cur.strip())
    final = []
    for ch in chunks:
        if len(ch) <= size * 1.5:
            final.append(ch)
        else:
            for i in range(0, len(ch), size - overlap):
                p = ch[i:i+size].strip()
                if len(p) > 40: final.append(p)
    return [c for c in final if len(c) > 40]


# ── FAISS ────────────────────────────────────────────────────────
def build_index(chunks, embed):
    vecs = embed.encode(chunks, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    vecs = np.array(vecs, dtype="float32")
    idx  = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    return idx


def retrieve(query, index, chunks, embed, k=TOP_K):
    qv = np.array(embed.encode([query], normalize_embeddings=True), dtype="float32")
    scores, idxs = index.search(qv, min(k, len(chunks)))
    results, seen = [], set()
    for sc, i in zip(scores[0], idxs[0]):
        if i >= 0 and sc > 0.2:
            key = chunks[i][:80]
            if key not in seen:
                seen.add(key)
                results.append((chunks[i], float(sc)))
    return results or [(chunks[idxs[0][0]], float(scores[0][0]))]


# ── LLM ─────────────────────────────────────────────────────────
def llm(client, system, user, temp=0.3, max_tok=1024):
    try:
        r = client.chat.completions.create(
            model=GROQ_MODEL, max_tokens=max_tok, temperature=temp,
            messages=[{"role":"system","content":system},
                      {"role":"user","content":user}],
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        err = str(e)
        if "401" in err or "authentication" in err.lower():
            st.error("Invalid Groq API key. Get a free one at console.groq.com")
        elif "429" in err or "rate" in err.lower():
            st.error("Rate limit hit. Wait a moment and retry.")
        else:
            st.error(f"API error: {e}")
        st.stop()


# ── Modules ─────────────────────────────────────────────────────
def answer_question(client, question, ctx_chunks, history):
    context = "\n\n---\n\n".join(f"[Excerpt {i+1}]:\n{ch}" for i,(ch,_) in enumerate(ctx_chunks))
    lines = []
    for m in history[-6:]:
        lines.append(("User" if m["role"]=="user" else "Assistant") + ": " + m["content"])
    hist_section = ("Previous conversation:\n" + "\n".join(lines) + "\n\n") if lines else ""
    sys = """You are an expert document analyst for AI/ML engineers and data scientists.
Answer ONLY from the provided excerpts. Be specific — include numbers, formulas, algorithms.
Use **bold** for key terms, bullet points for lists. 150-300 words.
If not found: say "This information is not in the document."
Never hallucinate."""
    usr = f"Document Excerpts:\n{context}\n\n{hist_section}Question: {question}\n\nAnswer:"
    return llm(client, sys, usr, temp=0.2, max_tok=700)


def summarize(client, text):
    sys = """You are an expert summarizer for technical documents.
Format:
**Overview:** [2-sentence summary]

**Key Topics:**
- **[Topic]**: [1-sentence explanation]
(8-12 bullets covering ALL major sections)

**Main Takeaway:** [1 sentence]"""
    if len(text) <= 10000:
        return llm(client, sys, "Summarize:\n\n" + text, max_tok=900)
    parts = []
    for i in range(0, min(len(text), 30000), 9500):
        piece = text[i:i+10000]
        if len(piece) < 100: break
        p = llm(client, "Summarize this section in 4 bullet points, be technical and specific.", piece, max_tok=400)
        parts.append(p)
        if len(parts) >= 3: break
    return llm(client, sys, "Combine these partial summaries:\n\n" + "\n\n".join(parts), max_tok=900)


def make_flashcards(client, text):
    sys = """Generate exactly 12 flashcards for AI/ML students.
Return ONLY valid JSON, no markdown fences:
[{"q":"question","a":"answer"},...]
Test key concepts, algorithms, definitions, formulas."""
    raw = llm(client, sys, "Document:\n" + text[:8000], temp=0.4, max_tok=1200)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            try: return json.loads(m.group())
            except: pass
    return [{"q":"Could not parse flashcards.","a":"Try regenerating."}]


def make_quiz(client, text):
    sys = """Generate 8 MCQ questions for AI/ML and Data Science topics.
Return ONLY valid JSON array, no markdown fences:
[{"q":"question","options":["A) ..","B) ..","C) ..","D) .."],"answer":"A","explanation":"why"},...]"""
    raw = llm(client, sys, "Document:\n" + text[:8000], temp=0.4, max_tok=1400)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            try: return json.loads(m.group())
            except: pass
    return []


def make_glossary(client, text):
    sys = """Extract 15-20 key technical terms and define them for an AI/ML engineer.
Return ONLY valid JSON array, no markdown fences:
[{"term":"...","definition":"..."},...]"""
    raw = llm(client, sys, "Document:\n" + text[:8000], temp=0.3, max_tok=1400)
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            try: return json.loads(m.group())
            except: pass
    return []


def extract_code(client, text):
    sys = """Find code snippets, algorithms, pseudocode, and formulas in the document.
For each: show it exactly, explain what it does, note the language/type.
If no code exists, convert algorithmic steps into clean pseudocode.
Format clearly with headers."""
    return llm(client, sys, "Document:\n" + text[:9000], temp=0.2, max_tok=1200)


def make_study_notes(client, text):
    sys = """Create structured study notes for an AI/ML engineer:

# Study Notes

## 1. Core Concepts
[each concept with 2-3 line explanation]

## 2. Algorithms & Techniques
[each with brief description and use case]

## 3. Key Formulas & Definitions
[listed clearly]

## 4. Practical Applications
[real-world use cases]

## 5. Critical Points to Remember
[5-7 bullets]

## 6. Connections to Other Topics
[relationships to other AI/ML areas]"""
    return llm(client, sys, "Document:\n" + text[:9000], temp=0.3, max_tok=1400)


def make_mindmap(client, text):
    sys = """Create a detailed text-based mind map using this ASCII tree format:

🧠 [CENTRAL TOPIC]
├── 📌 [Main Branch 1]
│   ├── [Sub-topic 1.1]
│   ├── [Sub-topic 1.2]
│   └── [Sub-topic 1.3]
├── 📌 [Main Branch 2]
│   └── [Sub-topics...]
└── 📌 [Main Branch N]
    └── [Sub-topics...]

4-6 main branches, be comprehensive."""
    return llm(client, sys, "Document:\n" + text[:8000], temp=0.3, max_tok=1000)


def make_insights(client, text):
    sys = """Extract 8 powerful insights for AI/ML engineers.
Format each as:
**[emoji] [Title]**: [2-3 sentence insight with specific data/numbers]
Focus on: surprising findings, key algorithms, performance metrics, limitations, novel ideas."""
    return llm(client, sys, "Document:\n" + text[:8000], temp=0.4, max_tok=900)


# ── UI helpers ───────────────────────────────────────────────────
def render_bullets(text, dot="dt"):
    html = ""
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line: continue
        if line.startswith(("- ","• ","* ")):
            html += f'<div class="bitem"><span class="bdot {dot}"></span><span>{line[2:]}</span></div>'
        elif re.match(r'^#{1,3} ', line):
            content = re.sub(r'^#{1,3} ', '', line)
            html += f'<p style="font-family:Syne,sans-serif;font-size:1rem;color:var(--gold2);margin:10px 0 4px;font-weight:700">{content}</p>'
        else:
            html += f'<p style="margin:4px 0;color:var(--muted2);font-size:.9rem">{line}</p>'
    return html


def render_chat(history):
    html = '<div class="chat-wrap">'
    for msg in history:
        content = msg["content"].replace("\n","<br>")
        sources = msg.get("sources",[])
        if msg["role"] == "user":
            html += f'<div style="display:flex;justify-content:flex-end"><div class="bubble b-user"><div class="blabel bl-u">YOU</div>{content}</div></div>'
        else:
            src_html = ""
            if sources:
                src_html = '<div class="chips">' + "".join(
                    f'<span class="chip">excerpt {i+1} · {sc:.0%}</span>'
                    for i, (_, sc) in enumerate(sources)) + "</div>"
            html += f'<div style="display:flex;justify-content:flex-start"><div class="bubble b-ai"><div class="blabel bl-a">DOC IQ</div>{content}{src_html}</div></div>'
    return html + "</div>"


def clear_doc():
    for k, v in _defaults.items():
        st.session_state[k] = v


# ════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:.8rem 0 1.2rem">
      <div style="font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;
        background:linear-gradient(135deg,#00d4b1,#7c6ff7);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent">🧠 DocIQ</div>
      <div style="font-size:.7rem;color:#5a6480;margin-top:2px">AI Document Intelligence v3</div>
    </div>
    """, unsafe_allow_html=True)

    api_key = st.text_input(
        "🔑 Groq API Key (free)",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Free key at console.groq.com — no credit card needed",
    )

    st.markdown("---")
    st.markdown('<p style="font-size:.75rem;color:#5a6480;font-weight:600;text-transform:uppercase;letter-spacing:.08em;margin:0 0 6px">Settings</p>', unsafe_allow_html=True)

    top_k = st.slider("Retrieval depth", 3, 12, TOP_K,
                      help="How many chunks to retrieve per question")
    show_src = st.toggle("Show source excerpts", value=True)

    model_label = st.selectbox(
        "Model",
        ["llama-3.1-8b-instant  (fast, free)",
         "llama3-70b-8192  (smarter, free)",
         "gemma2-9b-it  (alternative, free)"],
        index=0,
    )
    GROQ_MODEL = model_label.split(" ")[0]

    st.markdown("---")

    if st.session_state.doc_name:
        st.markdown(f"""
        <div class="docbox">
          <div style="font-size:.65rem;color:#5a6480;text-transform:uppercase;letter-spacing:.08em">Loaded Document</div>
          <div class="docbox-name">{st.session_state.doc_name}</div>
          <div class="docbox-meta">{st.session_state.doc_pages} pages · {st.session_state.doc_words:,} words · {len(st.session_state.chunks)} chunks</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("📂 Upload New Document", use_container_width=True):
            clear_doc()
            st.rerun()

        if st.button("🗑 Clear All & Reset", use_container_width=True):
            clear_doc()
            st.rerun()

    st.markdown("""
    <div style="margin-top:1.5rem;font-size:.68rem;color:#2a3050;text-align:center;line-height:1.9">
      Groq · LLaMA 3 · FAISS<br>sentence-transformers
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════
#  MAIN HEADER
# ════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-icon">🧠</div>
  <div>
    <div class="hero-title">DocIQ — AI Document Intelligence</div>
    <div class="hero-sub">PDF &amp; DOCX · Q&amp;A · Summary · Flashcards · Quiz · Glossary · Code · Study Notes · Mind Map</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── API key guard ────────────────────────────────────────────────
if not api_key or len(api_key.strip()) < 20:
    st.markdown("""
    <div class="card card-gold" style="text-align:center;padding:2.5rem">
      <div style="font-size:2.5rem;margin-bottom:.6rem">🔑</div>
      <div style="font-family:Syne,sans-serif;font-size:1.2rem;font-weight:700;color:#ffd97d;margin-bottom:.8rem">Free Groq API Key Required</div>
      <div style="color:#8892aa;font-size:.9rem;line-height:1.9">
        1. Visit <b style="color:#00d4b1">console.groq.com</b> &mdash; sign up free (no credit card)<br>
        2. Go to <b>API Keys</b> &rarr; <b>Create API Key</b><br>
        3. Paste your key in the sidebar on the left
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

client = make_client(api_key.strip())
embed  = load_embed()

# ════════════════════════════════════════════
#  UPLOAD SCREEN
# ════════════════════════════════════════════
if not st.session_state.doc_text:
    st.markdown('<div class="shdr">📂 Upload Your Document</div>', unsafe_allow_html=True)

    accepted = ["pdf", "docx"] if DOCX_OK else ["pdf"]
    fmt_note = "PDF and DOCX supported" if DOCX_OK else "PDF supported  |  pip install python-docx to enable DOCX"

    uploaded = st.file_uploader(
        fmt_note,
        type=accepted,
        label_visibility="visible",
    )

    if not DOCX_OK:
        st.info("💡 Enable DOCX support: `pip install python-docx`")

    if uploaded:
        with st.spinner(f"Processing **{uploaded.name}**…"):
            raw, npages = process_file(uploaded)
            if not raw.strip():
                st.error("No readable text found. Use a text-based (non-scanned) file.")
                st.stop()
            clean  = re.sub(r"\s{3,}", "\n\n", raw)
            clean  = re.sub(r"[^\S\n]+", " ", clean).strip()
            chunks = chunk_text(clean)
            index  = build_index(chunks, embed)

            st.session_state.doc_text    = clean
            st.session_state.doc_name    = uploaded.name
            st.session_state.doc_pages   = npages
            st.session_state.doc_words   = len(clean.split())
            st.session_state.chunks      = chunks
            st.session_state.faiss_index = index
        st.rerun()

# ════════════════════════════════════════════
#  MAIN INTERFACE (document loaded)
# ════════════════════════════════════════════
else:
    n_q = len(st.session_state.chat_history) // 2
    st.markdown(f"""
    <div class="stats">
      <div class="stat"><div class="sv">{st.session_state.doc_pages}</div><div class="sk">Pages</div></div>
      <div class="stat"><div class="sv">{st.session_state.doc_words:,}</div><div class="sk">Words</div></div>
      <div class="stat"><div class="sv">{len(st.session_state.chunks)}</div><div class="sk">Chunks</div></div>
      <div class="stat"><div class="sv">{n_q}</div><div class="sk">Questions</div></div>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs([
        "💬 Q&A Chat",
        "📋 Summary",
        "💡 Insights",
        "🃏 Flashcards",
        "🧪 Quiz",
        "📖 Glossary",
        "💻 Code & Formulas",
        "📝 Study Notes",
        "🗺 Mind Map",
    ])

    # ── TAB 1: Q&A ──────────────────────────────
    with tabs[0]:
        st.markdown('<div class="shdr">💬 Ask Anything About Your Document</div>', unsafe_allow_html=True)

        if st.session_state.chat_history:
            st.markdown(render_chat(st.session_state.chat_history), unsafe_allow_html=True)
            st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center;padding:2rem;color:#5a6480">
              <div style="font-size:1.5rem;margin-bottom:.4rem">💬</div>
              <div style="font-size:.9rem">Ask any question about your document<br>
              <span style="font-size:.8rem;color:#3a4560">
                e.g. "What algorithms are covered?", "Explain the model architecture", "What are the key results?"
              </span></div>
            </div>
            """, unsafe_allow_html=True)

        col_q, col_ask, col_clr = st.columns([7, 1.3, 1.1])
        with col_q:
            question = st.text_input("q", placeholder="Type your question…",
                                     label_visibility="collapsed", key="q_in")
        with col_ask:
            ask = st.button("Ask →", use_container_width=True)
        with col_clr:
            if st.button("Clear", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        if ask and question.strip():
            with st.spinner("Searching & answering…"):
                retrieved = retrieve(question, st.session_state.faiss_index,
                                     st.session_state.chunks, embed, k=top_k)
                ans = answer_question(client, question, retrieved,
                                      st.session_state.chat_history)
            st.session_state.chat_history.append({"role":"user","content":question})
            st.session_state.chat_history.append({
                "role":"assistant","content":ans,
                "sources": retrieved if show_src else [],
            })
            st.rerun()

        if show_src and st.session_state.chat_history:
            last_ai = next((m for m in reversed(st.session_state.chat_history) if m["role"]=="assistant"), None)
            if last_ai and last_ai.get("sources"):
                with st.expander("📎 Source excerpts used for last answer"):
                    for i, (ch, sc) in enumerate(last_ai["sources"]):
                        st.markdown(f"""
                        <div class="card card-teal" style="padding:1rem;margin-bottom:.5rem">
                          <div style="display:flex;justify-content:space-between;margin-bottom:.3rem">
                            <span style="color:var(--teal);font-size:.7rem;font-weight:700">EXCERPT {i+1}</span>
                            <span style="color:var(--muted);font-size:.68rem;font-family:'JetBrains Mono',monospace">relevance {sc:.0%}</span>
                          </div>
                          <div style="color:#8892aa;font-size:.86rem;line-height:1.55">{ch[:450]}{"…" if len(ch)>450 else ""}</div>
                        </div>""", unsafe_allow_html=True)

        if st.session_state.chat_history:
            chat_txt = "\n\n".join(
                ("Q" if m["role"]=="user" else "A") + ": " + m["content"]
                for m in st.session_state.chat_history
            )
            st.download_button("⬇ Download Chat", chat_txt,
                               file_name=st.session_state.doc_name + "_chat.txt",
                               mime="text/plain")

    # ── TAB 2: Summary ──────────────────────────
    with tabs[1]:
        st.markdown('<div class="shdr">📋 Document Summary</div>', unsafe_allow_html=True)
        if not st.session_state.summary:
            st.markdown('<p style="color:#5a6480;font-size:.9rem">Structured summary covering all major topics.</p>', unsafe_allow_html=True)
            if st.button("✨ Generate Summary"):
                with st.spinner("Summarizing…"):
                    st.session_state.summary = summarize(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Regenerate"):
                    st.session_state.summary = ""
                    st.rerun()
            st.markdown(f'<div class="card card-gold">{render_bullets(st.session_state.summary,"dg")}</div>',
                        unsafe_allow_html=True)
            st.download_button("⬇ Download", st.session_state.summary,
                               file_name=st.session_state.doc_name + "_summary.txt")

    # ── TAB 3: Insights ─────────────────────────
    with tabs[2]:
        st.markdown('<div class="shdr">💡 Key Insights & Findings</div>', unsafe_allow_html=True)
        if not st.session_state.insights:
            st.markdown('<p style="color:#5a6480;font-size:.9rem">AI-extracted insights, surprising findings, and critical data points.</p>', unsafe_allow_html=True)
            if st.button("🔍 Extract Insights"):
                with st.spinner("Extracting insights…"):
                    st.session_state.insights = make_insights(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Regenerate", key="ri"):
                    st.session_state.insights = ""
                    st.rerun()
            st.markdown(f'<div class="card card-violet">{render_bullets(st.session_state.insights,"dv")}</div>',
                        unsafe_allow_html=True)

    # ── TAB 4: Flashcards ───────────────────────
    with tabs[3]:
        st.markdown('<div class="shdr">🃏 Study Flashcards</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">12 auto-generated flashcards testing key concepts, algorithms & definitions.</p>', unsafe_allow_html=True)
        if not st.session_state.flashcards:
            if st.button("🃏 Generate Flashcards"):
                with st.spinner("Creating flashcards…"):
                    st.session_state.flashcards = make_flashcards(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 New Set", key="rfc"):
                    st.session_state.flashcards = ""
                    st.rerun()
            cards = st.session_state.flashcards
            if isinstance(cards, list):
                st.markdown('<div class="fc-grid">', unsafe_allow_html=True)
                for i, card in enumerate(cards):
                    st.markdown(f"""
                    <div class="fc">
                      <div class="fc-q">Q{i+1}: {card.get('q','')}</div>
                      <div class="fc-a">💬 {card.get('a','')}</div>
                    </div>""", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                fc_txt = "\n\n".join(f"Q{i+1}: {c.get('q','')}\nA: {c.get('a','')}" for i,c in enumerate(cards))
                st.download_button("⬇ Download Flashcards", fc_txt,
                                   file_name=st.session_state.doc_name + "_flashcards.txt")

    # ── TAB 5: Quiz ─────────────────────────────
    with tabs[4]:
        st.markdown('<div class="shdr">🧪 MCQ Self-Test Quiz</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">8 multiple-choice questions to test your understanding.</p>', unsafe_allow_html=True)
        if not st.session_state.quiz:
            if st.button("🧪 Generate Quiz"):
                with st.spinner("Building quiz…"):
                    st.session_state.quiz = make_quiz(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 New Quiz", key="rq"):
                    st.session_state.quiz = ""
                    st.rerun()
            questions = st.session_state.quiz
            if isinstance(questions, list) and questions:
                show_ans = st.toggle("👁 Reveal Answers", value=False)
                for i, q in enumerate(questions):
                    opts = "".join(f'<div class="quiz-o">{o}</div>' for o in q.get("options",[]))
                    ans  = f'<div class="quiz-a">✅ {q.get("answer","")} — {q.get("explanation","")}</div>' if show_ans else ""
                    st.markdown(f"""
                    <div class="quiz-q">
                      <div class="quiz-n">Question {i+1} / {len(questions)}</div>
                      <div class="quiz-t">{q.get('q','')}</div>
                      {opts}{ans}
                    </div>""", unsafe_allow_html=True)
            else:
                st.warning("Quiz generation failed — try regenerating.")

    # ── TAB 6: Glossary ─────────────────────────
    with tabs[5]:
        st.markdown('<div class="shdr">📖 Technical Glossary</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">15-20 key technical terms with definitions, extracted from your document.</p>', unsafe_allow_html=True)
        if not st.session_state.glossary:
            if st.button("📖 Build Glossary"):
                with st.spinner("Extracting terms…"):
                    st.session_state.glossary = make_glossary(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Rebuild", key="rgl"):
                    st.session_state.glossary = ""
                    st.rerun()
            terms = st.session_state.glossary
            if isinstance(terms, list) and terms:
                search = st.text_input("gl_s", placeholder="🔍 Filter terms…",
                                       label_visibility="collapsed", key="gl_search")
                filtered = [t for t in terms if not search
                            or search.lower() in t.get("term","").lower()
                            or search.lower() in t.get("definition","").lower()]
                st.markdown('<div class="card card-teal">', unsafe_allow_html=True)
                for t in filtered:
                    st.markdown(f"""
                    <div style="padding:.5rem 0;border-bottom:1px solid var(--bdr)">
                      <div class="gterm">{t.get('term','')}</div>
                      <div class="gdef">{t.get('definition','')}</div>
                    </div>""", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                glos_txt = "\n\n".join(t.get("term","") + "\n  " + t.get("definition","") for t in terms)
                st.download_button("⬇ Download Glossary", glos_txt,
                                   file_name=st.session_state.doc_name + "_glossary.txt")

    # ── TAB 7: Code & Formulas ──────────────────
    with tabs[6]:
        st.markdown('<div class="shdr">💻 Code Snippets & Formulas</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">Extracted code, pseudocode, mathematical formulas and algorithms with explanations.</p>', unsafe_allow_html=True)
        if not st.session_state.code_snippets:
            if st.button("💻 Extract Code & Formulas"):
                with st.spinner("Scanning document…"):
                    st.session_state.code_snippets = extract_code(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Re-extract", key="rce"):
                    st.session_state.code_snippets = ""
                    st.rerun()
            raw = st.session_state.code_snippets
            st.markdown(f'<div class="card card-teal"><div class="codebox">{raw}</div></div>',
                        unsafe_allow_html=True)
            st.download_button("⬇ Download", raw,
                               file_name=st.session_state.doc_name + "_code.txt")

    # ── TAB 8: Study Notes ──────────────────────
    with tabs[7]:
        st.markdown('<div class="shdr">📝 Structured Study Notes</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">Comprehensive notes organized for AI/ML engineering and Data Science revision.</p>', unsafe_allow_html=True)
        if not st.session_state.study_notes:
            if st.button("📝 Generate Study Notes"):
                with st.spinner("Writing notes…"):
                    st.session_state.study_notes = make_study_notes(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Regenerate", key="rsn"):
                    st.session_state.study_notes = ""
                    st.rerun()
            st.markdown(f'<div class="card card-violet">{render_bullets(st.session_state.study_notes,"dv")}</div>',
                        unsafe_allow_html=True)
            st.download_button("⬇ Download Notes", st.session_state.study_notes,
                               file_name=st.session_state.doc_name + "_notes.txt")

    # ── TAB 9: Mind Map ─────────────────────────
    with tabs[8]:
        st.markdown('<div class="shdr">🗺 Topic Mind Map</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a6480;font-size:.9rem">ASCII tree structure of all topics and their hierarchical connections.</p>', unsafe_allow_html=True)
        if not st.session_state.mindmap:
            if st.button("🗺 Generate Mind Map"):
                with st.spinner("Building mind map…"):
                    st.session_state.mindmap = make_mindmap(client, st.session_state.doc_text)
                st.rerun()
        else:
            c1, c2 = st.columns([8, 2])
            with c2:
                if st.button("🔄 Rebuild", key="rmm"):
                    st.session_state.mindmap = ""
                    st.rerun()
            st.markdown(f'<div class="card card-teal"><div class="codebox">{st.session_state.mindmap}</div></div>',
                        unsafe_allow_html=True)
            st.download_button("⬇ Download", st.session_state.mindmap,
                               file_name=st.session_state.doc_name + "_mindmap.txt")

# ── Footer ───────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:2rem 0 .5rem;color:#1e2440;font-size:.72rem">
  DocIQ v3 · Groq LLaMA 3 · FAISS · sentence-transformers · Streamlit
</div>
""", unsafe_allow_html=True)
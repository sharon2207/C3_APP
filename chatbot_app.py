import streamlit as st
import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Page Configuration ---
st.set_page_config(
    page_title="IoMT GenAI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Injecting Custom CSS ---
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

  /* ===== BASE RESET ===== */
  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #050b14;
    color: #c8d8e8;
  }

  /* ===== BACKGROUND GRID ===== */
  .stApp {
    background-color: #050b14;
    background-image:
      linear-gradient(rgba(0,220,200,0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,220,200,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
  }

  /* ===== SCROLLBAR ===== */
  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: #050b14; }
  ::-webkit-scrollbar-thumb { background: #00dcc8; border-radius: 10px; }

  /* ===== SIDEBAR ===== */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07111f 0%, #0a1a2e 100%);
    border-right: 1px solid rgba(0,220,200,0.15);
    padding-top: 1rem;
  }
  [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label {
    color: #00dcc8 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
  }
  [data-testid="stSidebar"] .stTextInput input {
    background: rgba(0,220,200,0.05) !important;
    border: 1px solid rgba(0,220,200,0.3) !important;
    border-radius: 6px !important;
    color: #00dcc8 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
  }

  /* ===== MAIN TITLE ===== */
  .main-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #00dcc8 0%, #4facfe 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
  }
  .main-subtitle {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.2em;
    color: rgba(0,220,200,0.5);
    text-transform: uppercase;
    margin-bottom: 2rem;
  }

  /* ===== TABS ===== */
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(0,220,200,0.04);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(0,220,200,0.1);
  }
  .stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: rgba(0,220,200,0.5) !important;
    background: transparent !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s ease;
    border: none !important;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,220,200,0.15), rgba(79,172,254,0.15)) !important;
    color: #00dcc8 !important;
    border: 1px solid rgba(0,220,200,0.3) !important;
  }
  .stTabs [data-baseweb="tab-panel"] {
    padding-top: 1.5rem;
  }

  /* ===== SECTION HEADER ===== */
  .section-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 1.5rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(0,220,200,0.12);
  }
  .section-header .icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, rgba(0,220,200,0.2), rgba(79,172,254,0.2));
    border: 1px solid rgba(0,220,200,0.3);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
  }
  .section-header h2 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800;
    font-size: 1.4rem !important;
    color: #e8f4f8 !important;
    margin: 0 !important;
  }
  .section-header p {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: rgba(0,220,200,0.5);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin: 0;
  }

  /* ===== CARDS ===== */
  .card {
    background: linear-gradient(135deg, rgba(7,17,31,0.9), rgba(10,26,46,0.9));
    border: 1px solid rgba(0,220,200,0.12);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.3s ease;
  }
  .card:hover { border-color: rgba(0,220,200,0.3); }

  /* ===== STATUS BADGES ===== */
  .badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    padding: 0.3rem 0.75rem;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }
  .badge-active {
    background: rgba(0,220,200,0.1);
    border: 1px solid rgba(0,220,200,0.4);
    color: #00dcc8;
  }
  .badge-inactive {
    background: rgba(255,80,80,0.08);
    border: 1px solid rgba(255,80,80,0.25);
    color: rgba(255,100,100,0.7);
  }
  .badge-dot-active {
    width: 6px; height: 6px; border-radius: 50%;
    background: #00dcc8;
    box-shadow: 0 0 6px #00dcc8;
    animation: pulse 2s infinite;
  }
  .badge-dot-inactive { width: 6px; height: 6px; border-radius: 50%; background: rgba(255,100,100,0.5); }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
  }

  /* ===== BUTTONS ===== */
  .stButton > button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    background: linear-gradient(135deg, rgba(0,220,200,0.15), rgba(79,172,254,0.15)) !important;
    border: 1px solid rgba(0,220,200,0.4) !important;
    color: #00dcc8 !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    height: auto !important;
    width: 100% !important;
    transition: all 0.25s ease !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,220,200,0.28), rgba(79,172,254,0.28)) !important;
    border-color: #00dcc8 !important;
    box-shadow: 0 0 20px rgba(0,220,200,0.2) !important;
    transform: translateY(-1px);
  }
  .stButton > button:active { transform: translateY(0px); }

  /* ===== INPUTS ===== */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea {
    background: rgba(0,220,200,0.04) !important;
    border: 1px solid rgba(0,220,200,0.2) !important;
    border-radius: 10px !important;
    color: #c8d8e8 !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 0.9rem !important;
    transition: border-color 0.25s ease;
  }
  .stTextInput > div > div > input:focus,
  .stTextArea > div > div > textarea:focus {
    border-color: rgba(0,220,200,0.6) !important;
    box-shadow: 0 0 0 3px rgba(0,220,200,0.08) !important;
  }
  .stTextInput label, .stTextArea label {
    color: rgba(0,220,200,0.6) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
  }

  /* ===== FILE UPLOADER ===== */
  [data-testid="stFileUploader"] {
    background: rgba(0,220,200,0.03) !important;
    border: 1px dashed rgba(0,220,200,0.25) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
  }
  [data-testid="stFileUploader"]:hover {
    border-color: rgba(0,220,200,0.5) !important;
    background: rgba(0,220,200,0.06) !important;
  }
  [data-testid="stFileUploader"] label {
    color: rgba(0,220,200,0.6) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }

  /* ===== CODE BLOCK ===== */
  .stCodeBlock {
    border: 1px solid rgba(0,220,200,0.15) !important;
    border-radius: 12px !important;
    background: rgba(0,220,200,0.03) !important;
  }

  /* ===== SPINNER ===== */
  .stSpinner > div { border-top-color: #00dcc8 !important; }

  /* ===== WARNING / INFO ===== */
  .stAlert {
    background: rgba(0,220,200,0.05) !important;
    border: 1px solid rgba(0,220,200,0.2) !important;
    border-radius: 10px !important;
    color: #c8d8e8 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
  }

  /* ===== RESPONSE TEXT ===== */
  .stMarkdown p {
    line-height: 1.75;
    color: #b8ccd8;
  }

  /* ===== DIVIDER ===== */
  hr { border-color: rgba(0,220,200,0.1) !important; }

  /* ===== HIDE STREAMLIT BRANDING ===== */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header { visibility: hidden; }

  /* ===== SIDEBAR LOGO ===== */
  .sidebar-logo {
    text-align: center;
    padding: 1rem 0 1.5rem 0;
    border-bottom: 1px solid rgba(0,220,200,0.1);
    margin-bottom: 1.5rem;
  }
  .sidebar-logo .pulse-ring {
    width: 56px; height: 56px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(0,220,200,0.2), rgba(79,172,254,0.2));
    border: 2px solid rgba(0,220,200,0.4);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem;
    margin: 0 auto 0.75rem auto;
    box-shadow: 0 0 20px rgba(0,220,200,0.2), inset 0 0 20px rgba(0,220,200,0.05);
  }
  .sidebar-logo span {
    display: block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.25em;
    color: rgba(0,220,200,0.5);
    text-transform: uppercase;
  }

  /* ===== CONTEXT STATUS BOX ===== */
  .context-box {
    background: rgba(0,220,200,0.04);
    border: 1px solid rgba(0,220,200,0.12);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
  }
</style>
""", unsafe_allow_html=True)


# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="pulse-ring">🩺</div>
        <span>IoMT GenAI v2.0</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**`// API CONFIGURATION`**")
    groq_api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_•••••••••••••••••••")

    if not groq_api_key:
        st.warning("⚡ API key required to activate all modules.")
    else:
        st.success("✅ System Online")

    st.markdown("---")
    st.markdown("""
    <div style='font-family: Space Mono, monospace; font-size: 0.63rem; color: rgba(0,220,200,0.35); letter-spacing: 0.12em; line-height: 2;'>
    MODEL → llama-3.3-70b<br>
    EMBED → all-MiniLM-L6-v2<br>
    STORE → FAISS<br>
    TEMP → 0.1
    </div>
    """, unsafe_allow_html=True)


# ===== MAIN HEADER =====
st.markdown("""
<div class="main-title">IoMT Research<br>Intelligence Suite</div>
<div class="main-subtitle">// Powered by Groq LLaMA · LangChain · FAISS · HuggingFace</div>
""", unsafe_allow_html=True)


# ===== HELPERS =====
def get_llm():
    return ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0.1)

def process_pdf(uploaded_file):
    with open("temp_upload.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    loader = PyPDFLoader("temp_upload.pdf")
    return loader.load()

@st.cache_resource
def create_vs(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    ts = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = ts.split_text(text)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_texts(docs, embeddings)


# ===== TABS =====
tab1, tab2, tab3, tab4 = st.tabs([
    "⬡  Paper Analyzer",
    "⬡  Code Generator",
    "⬡  Syllabus RAG",
    "⬡  Memory Quiz"
])

# ---- TAB 1: Paper Analyzer ----
with tab1:
    st.markdown("""
    <div class="section-header">
        <div class="icon">📄</div>
        <div>
            <h2>IEEE Paper Analyzer</h2>
            <p>Upload · Parse · Synthesize · Summarize</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_up, col_info = st.columns([3, 2])
    with col_up:
        up = st.file_uploader("Upload Research Paper (PDF)", type="pdf")
    with col_info:
        st.markdown("""
        <div class="card" style="height:100%; margin-top:1.8rem;">
            <div style="font-family: Space Mono, monospace; font-size:0.65rem; color:rgba(0,220,200,0.4); letter-spacing:0.1em; text-transform:uppercase; margin-bottom:0.5rem;">What this does</div>
            <div style="font-size:0.85rem; color:#9bb8cc; line-height:1.7;">
            Extracts key findings, methodology, IoMT contributions, and research gaps from IEEE-format papers using LLaMA 70B.
            </div>
        </div>
        """, unsafe_allow_html=True)

    if up:
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:0.6rem; margin: 0.75rem 0;">
            <span class="badge badge-active"><span class="badge-dot-active"></span> {up.name}</span>
            <span style="font-family: Space Mono, monospace; font-size:0.65rem; color:rgba(200,200,200,0.3);">{round(up.size/1024, 1)} KB</span>
        </div>
        """, unsafe_allow_html=True)

    if up and groq_api_key and st.button("▶  Run Analysis", key="analyze"):
        with st.spinner("Parsing document and running inference..."):
            docs = process_pdf(up)
            llm = get_llm()
            content = "\n".join([d.page_content for d in docs[:10]])
            response = llm.invoke(f"Summarize this paper's findings:\n\n{content[:6000]}")
            st.session_state['paper_context'] = response.content

        st.markdown("""<div class="card">""", unsafe_allow_html=True)
        st.markdown("**`// ANALYSIS OUTPUT`**")
        st.write(response.content)
        st.markdown("</div>", unsafe_allow_html=True)
        st.success("✅ Context saved to Memory Quiz")


# ---- TAB 2: Code Generator ----
with tab2:
    st.markdown("""
    <div class="section-header">
        <div class="icon">💻</div>
        <div>
            <h2>IoT Code Generator</h2>
            <p>Describe · Generate · Deploy</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    task = st.text_area(
        "Describe your task or component",
        height=120,
        placeholder="e.g. A Streamlit dashboard that displays real-time ECG data with anomaly alerts using MQTT..."
    )

    col_btn, col_hint = st.columns([1, 2])
    with col_btn:
        gen_clicked = st.button("⚡  Generate Code", key="generate")
    with col_hint:
        st.markdown("""
        <div style="font-family: Space Mono, monospace; font-size:0.65rem; color:rgba(0,220,200,0.3); letter-spacing:0.1em; padding-top:0.8rem;">
        Supports Python · Streamlit · Arduino · MQTT · REST APIs
        </div>
        """, unsafe_allow_html=True)

    if task and groq_api_key and gen_clicked:
        with st.spinner("Generating optimized code..."):
            llm = get_llm()
            resp = llm.invoke(f"Write clean, well-commented Python/Streamlit code for: {task}")
        st.markdown("**`// GENERATED CODE`**")
        st.code(resp.content, language='python')


# ---- TAB 3: Syllabus RAG ----
with tab3:
    st.markdown("""
    <div class="section-header">
        <div class="icon">📚</div>
        <div>
            <h2>Syllabus Q&A (RAG)</h2>
            <p>Retrieve · Augment · Generate</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    q = st.text_input("Ask a question from the syllabus", placeholder="What are the key protocols in IoMT security?")

    if q and groq_api_key and st.button("🔍  Search Syllabus", key="search"):
        with st.spinner("Retrieving relevant context and generating answer..."):
            vs = create_vs("data/syllabus.txt")
            retriever = vs.as_retriever()
            llm = get_llm()
            prompt = ChatPromptTemplate.from_template("Context: {context}\nQuestion: {question}")
            chain = ({"context": retriever, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())
            resp = chain.invoke(q)
            st.session_state['syllabus_context'] = resp

        st.markdown("""<div class="card">""", unsafe_allow_html=True)
        st.markdown("**`// RAG RESPONSE`**")
        st.write(resp)
        st.markdown("</div>", unsafe_allow_html=True)
        st.success("✅ Context saved to Memory Quiz")


# ---- TAB 4: Memory Quiz ----
with tab4:
    st.markdown("""
    <div class="section-header">
        <div class="icon">🧠</div>
        <div>
            <h2>Memory Retention Quiz</h2>
            <p>Adaptive MCQ Generation · Context-Aware · Spaced Repetition</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Context status
    has_paper = 'paper_context' in st.session_state
    has_syllabus = 'syllabus_context' in st.session_state

    paper_badge = 'badge-active"><span class="badge-dot-active"></span> Paper Loaded' if has_paper else 'badge-inactive"><span class="badge-dot-inactive"></span> No Paper'
    syllabus_badge = 'badge-active"><span class="badge-dot-active"></span> Syllabus Loaded' if has_syllabus else 'badge-inactive"><span class="badge-dot-inactive"></span> No Syllabus'

    st.markdown(f"""
    <div class="context-box">
        <div>
            <div style="font-family: Space Mono, monospace; font-size:0.6rem; color:rgba(0,220,200,0.35); letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.4rem;">Context Status</div>
            <div style="display:flex; gap:0.75rem; flex-wrap:wrap;">
                <span class="badge {paper_badge}</span>
                <span class="badge {syllabus_badge}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not has_paper and not has_syllabus:
        st.markdown("""
        <div class="card" style="text-align:center; padding: 2rem;">
            <div style="font-size:2rem; margin-bottom:0.75rem;">🔬</div>
            <div style="font-family: Space Mono, monospace; font-size:0.75rem; color:rgba(0,220,200,0.4); letter-spacing:0.1em;">
            No context loaded.<br>Analyze a paper or query the syllabus first.
            </div>
        </div>
        """, unsafe_allow_html=True)

    col_quiz, col_opts = st.columns([1, 2])
    with col_quiz:
        quiz_clicked = st.button("🎯  Generate Quiz", key="quiz")
    with col_opts:
        st.markdown("""
        <div style="font-family: Space Mono, monospace; font-size:0.65rem; color:rgba(0,220,200,0.3); letter-spacing:0.1em; padding-top:0.8rem;">
        3 randomized MCQs · Difficulty: Graduate · Answers revealed at end
        </div>
        """, unsafe_allow_html=True)

    if quiz_clicked:
        if not groq_api_key:
            st.warning("⚡ Please add your Groq API Key in the sidebar first.")
        else:
            context = st.session_state.get('paper_context', '') + " " + st.session_state.get('syllabus_context', '')
            if not context.strip():
                st.warning("Load context first: analyze a paper or ask a syllabus question.")
            else:
                with st.spinner("Generating adaptive quiz from your research context..."):
                    llm = get_llm()
                    prompt = f"""Act as an MCA Professor specializing in IoMT. Based on the following research/syllabus context, generate 3 challenging multiple-choice questions. 
For each question, provide 4 options (A, B, C, D) and reveal the correct answer at the end in an expandable section.

Context:
{context}"""
                    response = llm.invoke(prompt)

                st.markdown("""<div class="card">""", unsafe_allow_html=True)
                st.markdown("### `// ADAPTIVE QUIZ — SESSION ${}`".format(
                    str(hash(context))[:6].upper()
                ))
                st.write(response.content)
                st.markdown("</div>", unsafe_allow_html=True)
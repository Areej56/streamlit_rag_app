# streamlit_rag_app.py
# Complete Retrieval-Augmented Generation (RAG) Streamlit app
# Features included:
# - Upload PDF / TXT / DOCX files
# - Extract text, split into chunks
# - Build and persist FAISS vector stores (multiple named indices)
# - Use OpenAI embeddings for vectorization
# - Ask questions using Groq LLM, OpenAI LLM, or compare both side-by-side
# - Show retrieved source chunks and provenance
# - Download answers and source snippets
# - Save conversation history to JSON for persistence
# - Basic error handling and progress UI

import os
import io
import json
import hashlib
import tempfile
import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import List, Tuple

# LangChain imports
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from langchain.llms.base import LLM

# Groq client
from groq import Groq

# Document readers
try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    import docx
except Exception:
    docx = None

# -----------------------------
# Utility functions
# -----------------------------

def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


def save_json(path: Path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# -----------------------------
# Custom Groq LLM Wrapper for LangChain
# -----------------------------
class GroqLangChainLLM(LLM):
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant", temperature: float = 0.2):
        super().__init__()
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature

    @property
    def _llm_type(self) -> str:
        return "groq-llm"

    def _call(self, prompt: str, stop=None) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

# -----------------------------
# File text extraction helpers
# -----------------------------
def extract_text_from_pdf(file_stream: io.BytesIO) -> str:
    if PdfReader is None:
        raise ImportError("PyPDF2 is required to read PDF files. Install with `pip install PyPDF2`.")
    reader = PdfReader(file_stream)
    texts = [page.extract_text() or "" for page in reader.pages]
    return "
".join(texts)


def extract_text_from_docx(file_stream: io.BytesIO) -> str:
    if docx is None:
        raise ImportError("python-docx is required to read DOCX files. Install with `pip install python-docx`.")
    document = docx.Document(file_stream)
    return "
".join([p.text for p in document.paragraphs])


def extract_text_from_txt(file_stream: io.BytesIO) -> str:
    return file_stream.getvalue().decode("utf-8")


def extract_text(filename: str, file_stream: io.BytesIO) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf(file_stream)
    elif lower.endswith((".docx", ".doc")):
        return extract_text_from_docx(file_stream)
    else:
        return extract_text_from_txt(file_stream)

# -----------------------------
# Build / Load FAISS Vector Store
# -----------------------------
def build_faiss_index(docs: List[Tuple[str, str]], chunk_size=1000, chunk_overlap=200, persist_dir: Path = None):
    splitter = CharacterTextSplitter(separator="
", chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len)

    all_texts, metadatas = [], []
    for source_name, text in docs:
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            metadatas.append({"source": source_name, "chunk": i})

    embeddings = OpenAIEmbeddings()
    store = FAISS.from_texts(all_texts, embeddings, metadatas=metadatas)

    if persist_dir:
        persist_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(persist_dir))

    return store


def load_faiss_index(persist_dir: Path):
    embeddings = OpenAIEmbeddings()
    store = FAISS.load_local(str(persist_dir), embeddings)
    return store

# -----------------------------
# Persistence: store sessions and indices
# -----------------------------
BASE_DIR = Path(".rag_data")
BASE_DIR.mkdir(exist_ok=True)
INDICES_DIR = BASE_DIR / "indices"
INDICES_DIR.mkdir(exist_ok=True)
HISTORY_FILE = BASE_DIR / "qa_history.json"

if not HISTORY_FILE.exists():
    save_json(HISTORY_FILE, {"conversations": []})

# -----------------------------
# Streamlit UI
# -----------------------------

def sidebar_settings():
    st.sidebar.header("⚙️ Settings")

    env_openai = os.getenv("OPENAI_API_KEY") is not None
    env_groq = os.getenv("GROQ_API_KEY") is not None

    st.sidebar.markdown(f"OpenAI API Key set: **{env_openai}**")
    st.sidebar.markdown(f"Groq API Key set: **{env_groq}**")

    backend = st.sidebar.selectbox("Answer backend", ["Groq", "OpenAI", "Compare (Groq vs OpenAI)"], index=0)
    groq_model = st.sidebar.selectbox("Groq model", ["llama-3.1-8b-instant", "llama-3.1-70b-versatile"], index=0)
    openai_model = st.sidebar.selectbox("OpenAI model", ["gpt-4o-mini", "gpt-4o"], index=0)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.sidebar.slider("Top-k retrieval", 1, 10, 4)
    chunk_size = st.sidebar.number_input("Chunk size (chars)", 200, 4000, 1000, 100)
    chunk_overlap = st.sidebar.number_input("Chunk overlap (chars)", 0, 1000, 200, 50)
    persist_indices = st.sidebar.checkbox("Persist indices to disk", value=True)

    return {
        "backend": backend,
        "groq_model": groq_model,
        "openai_model": openai_model,
        "temperature": temperature,
        "top_k": top_k,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "persist_indices": persist_indices,
    }


def main():
    st.set_page_config(page_title="RAG App (Groq + OpenAI)", page_icon="📚", layout="wide")
    st.title("📚 RAG — Ask Questions from Uploaded Documents")

    settings = sidebar_settings()

    st.markdown("Upload documents (PDF, DOCX, TXT). Build or load an index, then ask questions. You can choose Groq or OpenAI as the generator, or compare both.")

    with st.expander("📁 Manage Indices", expanded=True):
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Create new index from uploaded files")
            uploaded_files = st.file_uploader("Upload documents (multiple allowed)", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="uploader")
            index_name = st.text_input("Index name (give a short identifier)", value="my_index")
            if st.button("Build index from uploads"):
                if not uploaded_files:
                    st.warning("Please upload at least one file to build an index.")
                else:
                    docs = []
                    for f in uploaded_files:
                        try:
                            text = extract_text(f.name, io.BytesIO(f.getvalue()))
                            docs.append((f.name, text))
                        except Exception as e:
                            st.error(f"Error reading {f.name}: {e}")
                    if docs:
                        persist_dir = INDICES_DIR / index_name if settings["persist_indices"] else None
                        with st.spinner("Building vector store (this may take a bit)..."):
                            store = build_faiss_index(docs, chunk_size=settings["chunk_size"], chunk_overlap=settings["chunk_overlap"], persist_dir=persist_dir)
                            st.success(f"Index '{index_name}' built successfully!")
                            st.session_state["current_index"] = index_name
        with col2:
            st.subheader("Load or delete existing indices")
            indices = [p.name for p in INDICES_DIR.iterdir() if p.is_dir()]
            selected = st.selectbox("Available indices", options=(indices or ["(no indices)"]))
            if selected and selected != "(no indices)":
                if st.button("Load index"):
                    try:
                        store = load_faiss_index(INDICES_DIR / selected)
                        st.session_state["faiss_store"] = store
                        st.session_state["current_index"] = selected
                        st.success(f"Loaded index '{selected}'")
                    except Exception as e:
                        st.error(f"Failed to load index: {e}")
                if st.button("Delete index"):
                    try:
                        import shutil
                        shutil.rmtree(INDICES_DIR / selected)
                        st.success(f"Deleted index '{selected}'")
                    except Exception as e:
                        st.error(f"Failed to delete index: {e}")

    st.markdown("---")

    colL, colR = st.columns([2, 1])

    with colL:
        st.subheader("Ask a question")
        user_question = st.text_area("Enter your question about the uploaded documents", height=100)

        if st.button("Get Answer"):
            if "faiss_store" not in st.session_state:
                st.warning("No index loaded. Please build or load an index first.")
            elif not user_question or user_question.strip() == "":
                st.warning("Please enter a question.")
            else:
                store = st.session_state["faiss_store"]
                retriever = store.as_retriever(search_kwargs={"k": settings["top_k"]})

                answers = {}

                # Groq path
                if settings["backend"] in ("Groq", "Compare (Groq vs OpenAI)"):
                    if not os.getenv("GROQ_API_KEY"):
                        st.error("GROQ_API_KEY missing in environment. Set it to use Groq.")
                    else:
                        groq_llm = GroqLangChainLLM(api_key=os.getenv("GROQ_API_KEY"), model=settings["groq_model"], temperature=settings["temperature"]) 
                        qa_groq = RetrievalQA.from_chain_type(llm=groq_llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
                        with st.spinner("Generating answer with Groq..."):
                            try:
                                res_groq = qa_groq(user_question)
                                answers["Groq"] = res_groq
                            except Exception as e:
                                st.error(f"Groq QA failed: {e}")

                # OpenAI path
                if settings["backend"] in ("OpenAI", "Compare (Groq vs OpenAI)"):
                    if not os.getenv("OPENAI_API_KEY"):
                        st.error("OPENAI_API_KEY missing in environment. Set it to use OpenAI.")
                    else:
                        openai_llm = ChatOpenAI(model=settings["openai_model"], temperature=settings["temperature"]) 
                        qa_openai = RetrievalQA.from_chain_type(llm=openai_llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
                        with st.spinner("Generating answer with OpenAI..."):
                            try:
                                res_openai = qa_openai(user_question)
                                answers["OpenAI"] = res_openai
                            except Exception as e:
                                st.error(f"OpenAI QA failed: {e}")

                # Display answers side-by-side when comparing
                if settings["backend"] == "Compare (Groq vs OpenAI)":
                    cols = st.columns(len(answers))
                    for i, (k, v) in enumerate(answers.items()):
                        with cols[i]:
                            st.subheader(f"{k} Answer")
                            text = v.get("result") or v.get("answer") or "(no answer)"
                            st.write(text)
                            if v.get("source_documents"):
                                st.markdown("**Retrieved sources:**")
                                for doc in v.get("source_documents"):
                                    meta = getattr(doc, "metadata", {})
                                    st.write(f"- {meta.get('source', 'unknown')} (chunk {meta.get('chunk', '-')})")

                else:
                    # Single backend; show result
                    key = "Groq" if settings["backend"] == "Groq" else "OpenAI"
                    res = answers.get(key)
                    if res:
                        st.subheader("Answer")
                        answer_text = res.get("result") or res.get("answer") or "(no answer)"
                        st.write(answer_text)

                        # source documents
                        source_docs = res.get("source_documents") or []
                        if source_docs:
                            st.markdown("---")
                            st.subheader("Retrieved source chunks")
                            for i, doc in enumerate(source_docs):
                                meta = getattr(doc, "metadata", {})
                                st.write(f"**{meta.get('source', 'unknown')}** — chunk {meta.get('chunk', '-')}")
                                snippet = doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else "")
                                st.caption(snippet)

                # Save to conversation history
                history = load_json(HISTORY_FILE) or {"conversations": []}
                entry = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "index": st.session_state.get("current_index", None),
                    "question": user_question,
                    "answers": {k: (v.get("result") or v.get("answer") or "") for k, v in answers.items()}
                }
                history["conversations"].append(entry)
                save_json(HISTORY_FILE, history)

                # Provide download buttons
                for k, v in answers.items():
                    text = v.get("result") or v.get("answer") or ""
                    btn_label = f"Download {k} answer"
                    st.download_button(label=btn_label, data=text, file_name=f"answer_{k}_{hash_text(user_question)}.txt")

                    # combined sources
                    sources_text = "

".join([f"SOURCE: {getattr(d, 'metadata', {}).get('source', 'unknown')} - chunk {getattr(d, 'metadata', {}).get('chunk', '-')}:
" + d.page_content for d in v.get("source_documents", [])])
                    if sources_text:
                        st.download_button(label=f"Download {k} sources", data=sources_text, file_name=f"sources_{k}_{hash_text(user_question)}.txt")

    with colR:
        st.subheader("Index & History")
        st.write(f"Current index: **{st.session_state.get('current_index', '(none)')}**")
        if st.button("Show conversation history"):
            history = load_json(HISTORY_FILE) or {"conversations": []}
            for c in history.get("conversations", [])[-20:][::-1]:
                st.markdown(f"**{c.get('timestamp')}** — index: {c.get('index')}")
                st.write(f"Q: {c.get('question')}")
                for k, ans in c.get("answers", {}).items():
                    st.write(f"{k} A: {ans}")
                st.markdown("---")

    st.markdown("---")
    st.caption(f"Built with LangChain + FAISS + Groq/OpenAI — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()

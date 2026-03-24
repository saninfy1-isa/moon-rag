# =============================
# 🌙✨ PRO RAG Chatbot (Streamlit)
# Features:
# - Streaming responses
# - Chat memory
# - Source citations
# - Better chunking
# - Ready for Hugging Face Spaces
# =============================

# Install:
# pip install streamlit faiss-cpu transformers sentence-transformers pypdf python-docx

import streamlit as st
import faiss
import numpy as np
from typing import List

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document

# =============================
# 🌙 UI
# =============================
st.set_page_config(page_title="Moon Pro RAG", page_icon="🌙", layout="wide")

st.markdown("""
<style>
body {background-color: #0b0f19; color: white;}
.chat {background: #111827; padding: 12px; border-radius: 12px; margin: 8px 0;}
</style>
""", unsafe_allow_html=True)

st.title("🌙✨ Moon Pro RAG Chatbot")

# =============================
# 📄 Loaders
# =============================

def load_txt(file):
    return file.read().decode("utf-8")

def load_pdf(file):
    reader = PdfReader(file)
    return "\n".join([p.extract_text() or "" for p in reader.pages])

def load_docx(file):
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

# =============================
# ✂️ Better Chunking
# =============================

def chunk_text(text, size=400, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start+size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
        start += size - overlap
    return chunks

# =============================
# 🔎 Vector Store
# =============================

class VectorStore:
    def __init__(self):
        self.embed = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.index = None
        self.texts = []

    def build(self, docs: List[str]):
        for d in docs:
            self.texts.extend(chunk_text(d))

        emb = self.embed.encode(self.texts).astype("float32")
        self.index = faiss.IndexFlatL2(emb.shape[1])
        self.index.add(emb)

    def search(self, query, k=4):
        q = self.embed.encode([query]).astype("float32")
        _, idx = self.index.search(q, k)
        return [(self.texts[i], i) for i in idx[0]]

# =============================
# 🤖 LLM (Streaming)
# =============================

# Removed - using extractive QA instead

# =============================
# 🧠 State
# =============================

if "store" not in st.session_state:
    st.session_state.store = None

if "chat" not in st.session_state:
    st.session_state.chat = []

# =============================
# 📂 Upload
# =============================

files = st.file_uploader("Upload files", accept_multiple_files=True)

if files:
    docs = []
    for f in files:
        try:
            if f.name.endswith(".txt"):
                docs.append(load_txt(f))
            elif f.name.endswith(".pdf"):
                docs.append(load_pdf(f))
            elif f.name.endswith(".docx"):
                docs.append(load_docx(f))
        except Exception as e:
            st.error(f"Error loading {f.name}: {str(e)}")

    if docs:
        vs = VectorStore()
        vs.build(docs)
        st.session_state.store = vs
        st.success("Documents indexed!")
    else:
        st.warning("⚠️ No documents were successfully loaded.")

# =============================
# 💬 Chat
# =============================

query = st.text_input("Ask...")

if query and st.session_state.store:
    results = st.session_state.store.search(query, k=2)
    
    # Extract answer from most relevant chunk
    best_answer = results[0][0] if results else "No relevant information found."
    
    # Display answer
    st.markdown(best_answer)
    
    # Store in history
    st.session_state.chat.append((query, best_answer))

# =============================
# 🧾 History
# =============================

if st.session_state.chat:
    st.divider()
    for q, a in st.session_state.chat[::-1]:
        st.markdown(f"**Q:** {q}")
        st.markdown(f"{a}")
        st.divider()

# =============================
# 🚀 Deploy Tip
# =============================
# Save this as app.py and upload to Hugging Face Spaces (Streamlit SDK)


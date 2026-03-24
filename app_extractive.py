# =============================
# 🌙✨ Moon Pro RAG Chatbot
# EXTRACTIVE QA VERSION - Returns actual document chunks
# =============================

import streamlit as st
import faiss
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer

# =============================
# 🌙 UI
# =============================
st.set_page_config(page_title="Moon Pro RAG", page_icon="🌙", layout="wide")
st.title("🌙✨ Moon Pro RAG Chatbot - Document Search")

# =============================
# 📄 File Loaders
# =============================
def load_txt(file) -> str:
    return file.read().decode("utf-8")

def load_pdf(file) -> str:
    from pypdf import PdfReader
    reader = PdfReader(file)
    return "\n".join([p.extract_text() or "" for p in reader.pages])

def load_docx(file) -> str:
    from docx import Document
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

# =============================
# ✂️ Document Chunking
# =============================
def chunk_text(text: str, size: int = 400, overlap: int = 120) -> List[str]:
    """Split documents into overlapping chunks."""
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
        """Build vector index from documents."""
        for d in docs:
            self.texts.extend(chunk_text(d))
        
        emb = self.embed.encode(self.texts).astype("float32")
        self.index = faiss.IndexFlatL2(emb.shape[1])
        self.index.add(emb)

    def search(self, query: str, k: int = 4):
        """Search for most relevant chunks."""
        q = self.embed.encode([query]).astype("float32")
        _, idx = self.index.search(q, k)
        return [(self.texts[i], i) for i in idx[0]]

# =============================
# 🧠 Session State
# =============================
if "store" not in st.session_state:
    st.session_state.store = None
if "chat" not in st.session_state:
    st.session_state.chat = []

# =============================
# 📂 File Upload
# =============================
st.subheader("📂 Upload Documents")
files = st.file_uploader("Choose files (TXT, PDF, DOCX)", accept_multiple_files=True)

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
        st.success(f"✅ Indexed {len(docs)} document(s) into {len(vs.texts)} chunks!")
    else:
        st.warning("⚠️ No documents were successfully loaded.")

# =============================
# 💬 Chat / Q&A
# =============================
st.subheader("🔍 Search Your Documents")

if st.session_state.store:
    query = st.text_input("Ask a question about your documents:")
    
    if query:
        st.write("---")
        results = st.session_state.store.search(query, k=4)
        
        st.write("### 📄 Relevant Sections:")
        for i, (chunk_content, chunk_idx) in enumerate(results, 1):
            with st.expander(f"📌 Result {i} (Chunk #{chunk_idx})", expanded=(i==1)):
                st.write(chunk_content)
        
        # Display sources
        sources = ", ".join([f"Chunk {idx}" for _, idx in results])
        st.info(f"✅ Found relevant sections: {sources}")
        
        # Store in chat history
        st.session_state.chat.append({
            "query": query,
            "results": [(c, i) for c, i in results]
        })
else:
    st.info("👆 Upload documents first to start asking questions!")

# =============================
# 🧾 Chat History
# =============================
if st.session_state.chat:
    st.subheader("📜 Search History")
    for i, item in enumerate(reversed(st.session_state.chat[-5:]), 1):
        st.write(f"**Q{i}:** {item['query']}")
        for chunk_id in [idx for _, idx in item['results']]:
            st.write(f"  - Found in Chunk {chunk_id}")
        st.write("---")

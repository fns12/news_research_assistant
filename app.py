import os
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # ✅ new import
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq


# ------------------------ CONFIG ------------------------
st.set_page_config(page_title="News Q&A (Groq + FAISS)", page_icon="🗞️", layout="wide")
load_dotenv()  # loads GROQ_API_KEY from .env

# Initialize session state for api_key
if "api_key" not in st.session_state:
    st.session_state.api_key = None

# 1. Try environment (.env or Streamlit secrets)
env_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", None)

# 2. If not in env/secrets, use session state
if not st.session_state.api_key and not env_key:
    st.session_state.api_key = st.text_input("🔑 Enter your GROQ API Key:", type="password")

# Final key (env/secrets > session_state > None)
api_key = env_key or st.session_state.api_key

if not api_key:
    st.warning("Please provide a GROQ API key to continue.")
    st.stop()

# Assign for downstream libs
os.environ["GROQ_API_KEY"] = api_key
st.success("✅ API key loaded! You can now run queries.")
DEFAULT_MODEL = "llama-3.3-70b-versatile"  # Groq model
TEMPERATURE = 0.0  # fixed since settings removed

# ------------------------ HELPERS ------------------------
@st.cache_data(show_spinner=False)
def load_urls(urls: List[str]):
    loader = UnstructuredURLLoader(urls=urls)
    return loader.load()

@st.cache_data(show_spinner=False)
def split_docs(_docs, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(_docs)

@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def make_vectorstore(_chunks):
    embeddings = get_embeddings()
    return FAISS.from_documents(_chunks, embeddings)

def build_llm(api_key: str, model_name: str, temperature: float = 0.0):
    if not api_key:
        st.error("❌ GROQ_API_KEY missing. Please set it in `.env` file.")
        st.stop()
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=temperature,
    )

def make_qa_chain(vs, llm):
    prompt_template = """
You are a precise assistant answering questions using ONLY the provided context.
If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}

Answer (concise, factual):
"""
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template.strip(),
    )
    retriever = vs.as_retriever(search_kwargs={"k": 4})
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
        verbose=False
    )
    return chain


# ------------------------ UI ------------------------
st.title("🗞️ News Q&A • Groq + FAISS + HuggingFace")
st.caption("Paste URLs ➜ build index ➜ ask questions. Key is read from `.env`.")

# Input URLs
st.subheader("1) Paste one or more article URLs (one per line)")
url_text = st.text_area(
    "URLs",
    placeholder="https://example.com/article-1\nhttps://example.com/article-2",
    height=120,
)

col_a, col_b, col_c = st.columns([1, 1, 2])
with col_a:
    build_clicked = st.button("🔎 Build Index", type="primary")
with col_b:
    clear_clicked = st.button("🗑️ Clear Index")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "docs" not in st.session_state:
    st.session_state.docs = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "qa" not in st.session_state:
    st.session_state.qa = None

if clear_clicked:
    st.session_state.vectorstore = None
    st.session_state.docs = None
    st.session_state.chunks = None
    st.session_state.qa = None
    st.success("Cleared the in-memory index.")

if build_clicked:
    urls = [u.strip() for u in url_text.splitlines() if u.strip()]
    if not urls:
        st.warning("Please paste at least one URL.")
    else:
        with st.spinner("Loading URLs..."):
            docs = load_urls(urls)
        if not docs:
            st.error("No text could be loaded from the given URLs.")
        else:
            with st.spinner("Splitting into chunks..."):
                chunks = split_docs(docs)
            with st.spinner("Building FAISS vector store..."):
                vs = make_vectorstore(chunks)
            st.session_state.docs = docs
            st.session_state.chunks = chunks
            st.session_state.vectorstore = vs
            st.success(f"Indexed {len(chunks)} chunks from {len(urls)} URL(s).")

# Q&A section
st.subheader("2) Ask a question about the indexed articles")
query = st.text_input("Your question", placeholder="e.g., What did the article say about Tesla?")
ask_clicked = st.button("💬 Ask")

if ask_clicked:
    if not st.session_state.vectorstore:
        st.warning("Please build the index first.")
    else:
        with st.spinner("Querying Groq and retrieving relevant chunks..."):
            llm = build_llm(api_key, DEFAULT_MODEL, TEMPERATURE)

            # Build QA chain if not already built
            qa = st.session_state.qa or make_qa_chain(st.session_state.vectorstore, llm)
            st.session_state.qa = qa

            # Run query
            result = qa.invoke(query)

        st.markdown("### ✅ Answer")
        st.write(result["result"])

        # # 🔎 Sources with score filtering
        # st.markdown("### 🔎 Sources")
        # sources = result.get("source_documents", [])
        # threshold = 0.7
        # filtered_sources = [
        #     doc for doc in sources if doc.metadata.get("score", 0) >= threshold
        # ]

        # if filtered_sources:
        #     for i, doc in enumerate(filtered_sources, 1):
        #         src = doc.metadata.get("source") or doc.metadata.get("url") or "Unknown Source"
        #         with st.expander(f"Source {i}: {src}"):
        #             st.write(doc.page_content[:1500] + ("..." if len(doc.page_content) > 1500 else ""))
        # else:
        #     st.warning("No reliable sources found for this answer.")

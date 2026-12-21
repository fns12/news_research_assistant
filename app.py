import logging
import os
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq


# ------------------------ CONFIG ------------------------
st.set_page_config(page_title="News Q&A (Groq + FAISS)", page_icon="🗞️", layout="wide")
load_dotenv()  # loads GROQ_API_KEY from .env

# Streamlit Cloud also exposes root-level secrets as environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_MODEL = "openai/gpt-oss-120b"  # Groq model
TEMPERATURE = 0.0  # fixed since settings removed


# ------------------------ HELPERS ------------------------
def load_urls(urls: List[str]):
    loader = UnstructuredURLLoader(urls=urls)
    return loader.load()

def split_docs(_docs, chunk_size=1200, chunk_overlap=300):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(_docs)

@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Cache only the embedding model instance (safe to reuse)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-MiniLM-L3-v2",
        model_kwargs={"device": "cpu"}
    )

def make_vectorstore(_chunks):
    """Always rebuild vectorstore when new chunks come in."""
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
        reasoning_effort="low",
        max_retries=4,
    )

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def make_qa_chain(vs, llm):
    prompt_template = """
You are a helpful assistant. Use the provided context to answer the question as accurately as possible. 
If the context does not fully answer it, say "The article does not mention this directly, but here's what it says: ..." 
Do not make up facts beyond the context.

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
    retriever = vs.as_retriever(search_kwargs={"k": 8})
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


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

            with st.spinner("Creating QA chain..."):
                llm = build_llm(GROQ_API_KEY, DEFAULT_MODEL, TEMPERATURE)
                qa = make_qa_chain(vs, llm)  # 🚨 build fresh QA chain

            # ✅ Always overwrite session state
            st.session_state.docs = docs
            st.session_state.chunks = chunks
            st.session_state.vectorstore = vs
            st.session_state.qa = qa  

            st.success(f"Indexed {len(chunks)} chunks from {len(urls)} URL(s).")

# Q&A section
st.subheader("2) Ask a question about the indexed articles")
query = st.text_input("Your question", placeholder="e.g., What did the article say about Tesla?")
ask_clicked = st.button("💬 Ask")

if ask_clicked:
    if not st.session_state.vectorstore:
        st.warning("Please build the index first.")
    elif not query.strip():
        st.warning("Please type a question.")
    else:
        with st.spinner("Querying Groq and retrieving relevant chunks..."):
            llm = build_llm(GROQ_API_KEY, DEFAULT_MODEL, TEMPERATURE)

            # Build QA chain if not already built
            qa = st.session_state.qa or make_qa_chain(st.session_state.vectorstore, llm)
            st.session_state.qa = qa

            # Run query
            try:
                answer = qa.invoke(query)
            except Exception:
                logging.exception("Groq request failed")
                st.error("The language model request failed. Please wait a minute and try again.")
                st.stop()

        st.markdown("### ✅ Answer")
        st.write(answer)

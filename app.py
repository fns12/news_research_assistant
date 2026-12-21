import logging
import os
import re
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from unstructured.partition.html import partition_html


# ------------------------ CONFIG ------------------------
st.set_page_config(page_title="News Q&A (Groq + FAISS)", page_icon="🗞️", layout="wide")
load_dotenv()  # loads GROQ_API_KEY from .env

def get_api_key():
    """Read the key from the environment (.env) or from Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except FileNotFoundError:  # no secrets file, as in a local run
            key = ""
    return key

GROQ_API_KEY = get_api_key()
DEFAULT_MODEL = "openai/gpt-oss-120b"  # Groq model
TEMPERATURE = 0.0  # fixed since settings removed
REQUEST_HEADERS = {
    "User-Agent": "NewsResearchAssistant/1.0 (+https://github.com/fns12/news_research_assistant)"
}


# ------------------------ HELPERS ------------------------
def load_urls(urls: List[str]):
    """Load each URL separately so that one bad link does not hide the reason."""
    docs, failures = [], []
    for url in urls:
        try:
            # Raises an error if the site refuses the request or the link is not a web page
            elements = partition_html(url=url, headers=REQUEST_HEADERS)
            text = "\n\n".join(str(el) for el in elements).strip()
        except Exception as e:
            logging.exception("Could not load %s", url)
            status = re.search(r"provided URL: (\d{3})", str(e))
            if status:
                failures.append(f"{url}: the site refused the request (HTTP {status.group(1)})")
            else:
                failures.append(f"{url}: the page could not be read ({type(e).__name__})")
            continue
        if text:
            docs.append(Document(page_content=text, metadata={"source": url}))
        else:
            failures.append(f"{url}: no article text found")
    return docs, failures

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
        st.error("❌ GROQ_API_KEY missing. Set it in a `.env` file, or in the app's Secrets on Streamlit Cloud.")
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
            docs, failures = load_urls(urls)

        for failure in failures:
            st.warning(failure)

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

            st.success(f"Indexed {len(chunks)} chunks from {len(docs)} URL(s).")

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

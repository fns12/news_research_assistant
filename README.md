# 📊 News Research Assistant

An AI-powered research tool built with **Streamlit**, **LangChain**, and **FAISS** to help analysts quickly process news articles, financial reports, and research documents.

Simply paste a **URL**, and the assistant will extract the content, build a searchable knowledge base, and answer your questions using advanced **retrieval-augmented generation (RAG)**.

---

## 🚀 Features

* **URL Input** – Extracts text directly from online articles using LangChain’s *UnstructuredURLLoader*.
* **Text Chunking** – Splits large documents into smaller sections for efficient retrieval.
* **Vector Search** – Stores embeddings in **FAISS** for fast similarity search.
* **Embeddings** – Uses HuggingFace model `all-MiniLM-L6-v2` for semantic vectorization.
* **AI-Powered Q\&A** – Queries are matched with relevant chunks and answered using **Groq LLM API**.
* **Simple Streamlit UI** – Easy-to-use web app with sidebar for API key and settings.

---

## 🛠 Tech Stack

* **Frontend/UI**: Streamlit
* **LLM Orchestration**: LangChain
* **Vector Database**: FAISS
* **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)
* **Language Model**: Groq API
* **Text Extraction**: LangChain `UnstructuredURLLoader`

---

## 📂 Project Structure

```
📁 News Research Assistant/
│── notebooks/
│   ├── 1_text_loaders_splitters.ipynb   # Extracting and chunking text from URLs
│   ├── 2_faiss_tutorial.ipynb           # FAISS basics & similarity search
│   ├── 3_retrieval.ipynb                # Retrieval pipeline
│── main.py                              # Streamlit app entry point
│── requirements.txt                     # Python dependencies
│── README.md                            # Project documentation
│── .env                                 # Stores GROQ_API_KEY (ignored in Git)
```

---

## ⚙️ Installation & Running

### 1. Get Your GROQ API Key

* [Sign up on GROQ](https://groq.com/) to generate an API key.
* You can provide the key in two ways:

  * **Option A (recommended):** Create a `.env` file in the project root:

    ```bash
    echo "GROQ_API_KEY=your_api_key_here" > .env
    ```
  * **Option B:** Run the app and enter your API key in the text field when prompted.

---

### 2. Clone the Repository

```bash
git clone https://github.com/fns12/news-research-assistant.git
cd news-research-assistant
```

### 3. Create & Activate a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate # macOS/Linux
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit App

```bash
streamlit run main.py
```

---


## 📌 How It Works

1. **URL Input** → User enters a news/article URL.
2. **Text Extraction** → LangChain `UnstructuredURLLoader` extracts raw text.
3. **Chunking** → Text is split into smaller passages.
4. **Embeddings** → Each chunk is converted into vectors with HuggingFace embeddings.
5. **FAISS Indexing** → Chunks are stored in a FAISS vector database.
6. **User Query** → Query is embedded and matched with relevant chunks from FAISS.
7. **Groq LLM** → Retrieved chunks + query are passed to the LLM, which generates an accurate answer.

---

## 📜 License

MIT License – feel free to use and modify this project.

---

## 🙌 Acknowledgments

* [Streamlit](https://streamlit.io)
* [LangChain](https://www.langchain.com/)
* [HuggingFace](https://huggingface.co)
* [FAISS](https://github.com/facebookresearch/faiss)
* [Groq](https://groq.com)



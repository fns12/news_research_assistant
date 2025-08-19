# 📊 News Research Assistant

An AI-powered research tool built with **Streamlit**, **LangChain**, and **FAISS** to help analysts quickly process news articles, financial reports, and research documents.

Simply paste a **URL**, and the assistant will extract the content, build a searchable knowledge base, and answer your questions using advanced **retrieval-augmented generation (RAG)**.
![Streanlit UI Screenshot](assets/streamlit_ui.png)

---

## 🚀 Features

* **URL Input** – Extracts text directly from online articles using LangChain’s *UnstructuredURLLoader*.
* **Text Chunking** – Splits large documents into smaller sections for efficient retrieval.
* **Vector Search** – Stores embeddings in **FAISS** for fast similarity search.
* **Embeddings** – Uses HuggingFace model `all-MiniLM-L6-v2` for semantic vectorization.
* **AI-Powered Q\&A** – Queries are matched with relevant chunks and answered using **Groq LLM API**.
* **Simple Streamlit UI** – Easy-to-use web app.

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
│── app.py                              # Streamlit app entry point
│── requirements.txt                     # Python dependencies
│── README.md                            # Project documentation
│── .env                                 # Stores GROQ_API_KEY (ignored in Git)
```

---

# ⚙️ Installation & Running

## 🔑 Setting up Groq API Key

For this project, you need a **Groq API key**.

1. Sign up at [Groq](https://console.groq.com/) and get your API key.
2. Create a `.env` file in the root folder and add:

```bash
echo "GROQ_API_KEY=your_api_key_here" > .env
```

---

## 📦 Installation

1. **Clone the repository**

```bash
git clone https://github.com/fns12/news-research-assistant.git
cd news-research-assistant
```

2. **Create a virtual environment & activate it**

```bash
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate # macOS/Linux
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

> ⚠️ **Note:** For deployment purposes we included `magic` in requirements.
> If you are running locally, install `magic-bin` instead:
>
> ```bash
> pip install python-magic-bin
> ```

---

## 🚀 Run the Streamlit app

```bash
streamlit run app.py
```

---

## 🚀 Using the Live Demo

You can try the deployed app here: **[Live Demo](https://news-research-assistant12.streamlit.app/)**

When running the demo, you need to provide your **GROQ API Key**:

  1. Go to manage app,click the **three dots (⋮)** → **Settings** → **Secrets**.
  2. Add your key in the following format:

     ```
     GROQ_API_KEY="your_api_key_here"
     ```
  3. Save and restart the app.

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



# 📊 News Research Assistant

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white&style=for-the-badge)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white&style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white&style=for-the-badge)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

An AI-powered research tool built with **Streamlit**, **LangChain**, and **FAISS** to help analysts quickly process news articles, financial reports, and research documents.

Simply paste a **URL**, and the assistant will extract the content, build a searchable knowledge base, and answer your questions using **retrieval-augmented generation (RAG)**.

🌐 **[Live Demo](https://news-research-assistant12.streamlit.app/)**

![Streamlit UI Screenshot](assets/streamlit_ui.png)

---

## 🚀 Features

* **URL Input**: extracts text directly from online articles using LangChain’s *UnstructuredURLLoader*.
* **Text Chunking**: splits large documents into smaller sections for efficient retrieval.
* **Vector Search**: stores embeddings in **FAISS** for fast similarity search.
* **Embeddings**: uses the HuggingFace model `paraphrase-MiniLM-L3-v2` for semantic vectorization.
* **AI-Powered Q\&A**: matches queries with relevant chunks and answers them using the **Groq LLM API**.
* **Simple Streamlit UI**: easy-to-use web app.

---

## 🛠 Tech Stack

* **Frontend/UI**: Streamlit
* **LLM Orchestration**: LangChain
* **Vector Database**: FAISS
* **Embeddings**: HuggingFace (`paraphrase-MiniLM-L3-v2`)
* **Language Model**: `openai/gpt-oss-120b` via the Groq API
* **Text Extraction**: LangChain `UnstructuredURLLoader`

---

## 📂 Project Structure

```
news_research_assistant/
├── notebooks/
│   ├── 1_text_loaders_splitters.ipynb   # Extracting and chunking text from URLs
│   ├── 2_faiss_tutorial.ipynb           # FAISS basics & similarity search
│   └── 3_retrieval.ipynb                # Retrieval pipeline
├── assets/                              # Screenshots
├── app.py                               # Streamlit app entry point
├── requirements.txt                     # Python dependencies
└── .env                                 # Stores GROQ_API_KEY (not committed)
```

---

## ⚙️ Installation & Running

1. **Clone the repository**

```bash
git clone https://github.com/fns12/news_research_assistant.git
cd news_research_assistant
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

> ⚠️ **Note:** `requirements.txt` includes `python-magic` for deployment.
> On Windows, install `python-magic-bin` instead:
>
> ```bash
> pip install python-magic-bin
> ```

4. **Set up your Groq API key**

Sign up at [Groq](https://console.groq.com/), get an API key, and create a `.env` file in the root folder:

```bash
echo "GROQ_API_KEY=your_api_key_here" > .env
```

5. **Run the Streamlit app**

```bash
streamlit run app.py
```

---

## 🌐 Using the Live Demo

Try the deployed app here: **[Live Demo](https://news-research-assistant12.streamlit.app/)**

If you deploy your own copy on Streamlit Cloud, add your **Groq API key** as a secret:

  1. Go to **Manage app** → click the **three dots (⋮)** → **Settings** → **Secrets**.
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

MIT License. Feel free to use and modify this project.

---

## 🙌 Acknowledgments

* [Streamlit](https://streamlit.io)
* [LangChain](https://www.langchain.com/)
* [HuggingFace](https://huggingface.co)
* [FAISS](https://github.com/facebookresearch/faiss)
* [Groq](https://groq.com)

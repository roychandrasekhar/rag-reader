# RAG Pipeline with GROQ + FAISS + Checksum Indexing
### This project implements a local RAG (Retrieval Augmented Generation) pipeline using:  
- Groq LLMs (free model)
- HuggingFace sentence embeddings
- FAISS vector store
- Automatic checksum-based reindexing
- Support for TXT, MD, and PDF documents

---
### What it supports ?
- FAST re-load using FAISS cache
- Automatic checksum detection
- Only rebuilds when documents change
- Handles deleted, edited, or added files
- Works even when checksum/index files are missing

---
How to setup and run the Project? Follow the steps below:

```bash
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
python3 main.py "your question relevent to the document"
```

---
### Notes
- Create required directories. `mkdir -p docs vectorstore`
- Store your PDF or text file inside the `docs/` folder.
- Make sure you add your `GROQ_API_KEY` in a `.env` file in root folder.
```
GROQ_API_KEY=your_api_key_here
MODEL_NAME=model_name
```


---
### Execution flow

- On every run:
-- A SHA-256 checksum is generated for all files in docs/
-- Stored in vectorstore/checksum.txt
- If no change → load FAISS cache
- If files changed (added/removed/updated) → rebuild FAISS index automatically

This makes indexing fast, avoids reprocessing PDFs, and ensures results are always fresh.

---
### How It Works Internally

1. Load Documents
    - Reads `.pdf`, `.txt`, `.md` from docs/
1. Compute Checksum
    - Detects if any file changed compared to last run
1. Index or Load
    - If new/changed files → rebuild FAISS index
    - Else → load existing `index.faiss` + `index.pkl`
1. Chunk Text
    - Split into 1000–token chunks with 200 overlap
1. Vector Embeddings
    - Converts chunks → vectors using MiniLM model
1. Similarity Search
    - Finds nearest chunks relevant to the query
1. Groq LLM Answering
    - LLM uses retrieved context to answer accurately

---
### Test case screenshots

#### image 1
<p align="left">
  <img src="images/test1.jpg">
</p>

#### image 2
<p align="left">
  <img src="images/test2.jpg">
</p>

#### image 3
<p align="left">
  <img src="images/test3.jpg">
</p>
---
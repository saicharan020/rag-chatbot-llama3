# RAG Chatbot with Llama 3

A Retrieval-Augmented Generation (RAG) chatbot built using Streamlit, FAISS, Sentence Transformers, and Ollama.

## Features

* Upload PDF documents
* Semantic search using vector embeddings
* FAISS vector database
* ChatGPT-style interface
* Conversational memory
* Source citations
* Page-level references
* Local Llama 3 inference using Ollama

## Architecture

PDF Upload
↓
Chunking
↓
Embeddings (Sentence Transformers)
↓
FAISS Vector Search
↓
Top-K Retrieval
↓
Llama 3 (Ollama)
↓
Answer + Sources

## Tech Stack

* Python
* Streamlit
* FAISS
* Sentence Transformers
* Ollama
* Llama 3

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app_upload.py
```

## Future Improvements

* Multiple PDF support
* Model selection (Llama3 / Mistral / Gemma)
* Query rewriting
* Hybrid search
* Persistent chat history

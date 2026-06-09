RAG Chatbot using Llama 3

This project is a simple Retrieval-Augmented Generation (RAG) chatbot that allows users to upload a PDF and ask questions about its contents.

I built this project to understand the core components behind modern AI assistants that answer questions from private documents. Instead of relying only on a language model's training data, the application retrieves relevant information from the uploaded document and provides that context to Llama 3 before generating a response.

How it Works

1. A PDF document is uploaded through the Streamlit interface.
2. The document is split into smaller text chunks.
3. Each chunk is converted into vector embeddings using Sentence Transformers.
4. The embeddings are stored in a FAISS vector index.
5. When a user asks a question, the question is converted into an embedding and matched against the most relevant chunks.
6. The retrieved context is sent to Llama 3 through Ollama.
7. The model generates an answer based on the retrieved information.

Technologies Used

•	Python
•	Streamlit
•	FAISS
•	Sentence Transformers (all-MiniLM-L6-v2)
•	Ollama
•	Llama 3

Features

•	PDF upload and processing
•	Semantic search using vector embeddings
•	Retrieval-Augmented Generation (RAG)
•	Conversational interface
•	Chat memory
•	Source chunk display for transparency

Running the Project

Install dependencies:

pip install -r requirements.txt

Start the application:
streamlit run app_upload.py

Make sure Ollama is running locally and that the Llama 3 model is installed before launching the application.

Future Improvements

•	Support multiple PDF documents
•	Add document citations with page references
•	Implement reranking for better retrieval quality
•	Add model selection (Llama 3, Mistral, Gemma)
•	Persist vector indexes between sessions

What I Learned

Building this project helped me understand the complete RAG workflow, including document ingestion, text chunking, embedding generation, vector similarity search, prompt construction, and LLM integration. It also provided hands-on experience with local AI deployment using Ollama.

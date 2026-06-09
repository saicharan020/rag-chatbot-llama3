import streamlit as st
import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer
from ollama import chat

# Page title
st.title("📚 RAG Chatbot")
st.write("Ask questions about your PDF")

# Load FAISS index
index = faiss.read_index("faiss_index.bin")

# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# User input
question = st.text_input("Enter your question")

if st.button("Ask"):

    # Convert question to embedding
    question_embedding = model.encode([question])

    # Search top 3 matching chunks
    distances, indices = index.search(
        np.array(question_embedding),
        k=3
    )

    # Build context
    context = "\n\n".join(
        [chunks[i] for i in indices[0]]
    )

    # Show retrieved chunks
    st.subheader("Retrieved Chunks")

    for idx, i in enumerate(indices[0], start=1):
        st.write(f"### Chunk {idx}")
        st.write(chunks[i])

    # Create prompt
    prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}
"""

    # Send to Llama 3
    response = chat(
        model="llama3",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # Show answer
    st.subheader("Answer")
    st.write(response["message"]["content"])
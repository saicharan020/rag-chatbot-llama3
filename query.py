import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from ollama import chat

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

while True:
    question = input("\nAsk a question (or type 'exit'): ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # Convert question to vector
    question_embedding = model.encode([question])

    # Search top 5 chunks
    distances, indices = index.search(
        np.array(question_embedding),
        k=5
    )

    # Build context
    context = "\n\n".join([chunks[i] for i in indices[0]])

    prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}
"""

    response = chat(
        model="llama3",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAnswer:\n")
    print(response["message"]["content"])
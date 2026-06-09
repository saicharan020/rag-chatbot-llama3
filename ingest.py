import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
docs = loader.load()

print(f"Loaded {len(docs)} pages")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(docs)

print(f"Total chunks: {len(chunks)}")

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)

# Create embeddings
texts = [chunk.page_content for chunk in chunks]

embeddings = model.encode(texts)

print(f"Created {len(embeddings)} embeddings")

# Create FAISS index
dimension = embeddings.shape[1]

faiss_index = faiss.IndexFlatL2(dimension)

faiss_index.add(np.array(embeddings))

print("Vectors stored in FAISS successfully!")

faiss.write_index(faiss_index, "faiss_index.bin")

print("FAISS index saved!")

with open("chunks.pkl", "wb") as f:
    pickle.dump(texts, f)

print("Chunks saved!")
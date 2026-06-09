import streamlit as st
import faiss
import numpy as np
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from ollama import chat

# PAGE CONFIG

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Chatbot")

# SESSION STATE

if "messages" not in st.session_state:
    st.session_state.messages = []

# SIDEBAR

st.sidebar.title("📚 Controls")

st.sidebar.markdown("""
### Features
- PDF Upload
- Semantic Search
- Chat Memory
- Source Citations
- Page References
""")

if st.sidebar.button("Clear Chat"):

    st.session_state.messages = []

    if "index" in st.session_state:
        del st.session_state.index
        del st.session_state.texts
        del st.session_state.pages

    st.rerun()

# DISPLAY CHAT HISTORY

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# PDF UPLOAD

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    if st.sidebar.button("Process PDF"):

        with st.spinner("Processing PDF..."):

            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            chunks = splitter.split_documents(docs)

            texts = []
            pages = []

            for chunk in chunks:
                texts.append(chunk.page_content)
                pages.append(
                    chunk.metadata.get("page", 0)
                )

            model = SentenceTransformer(
                "all-MiniLM-L6-v2",
                local_files_only=True
            )

            embeddings = model.encode(texts)

            dimension = embeddings.shape[1]

            index = faiss.IndexFlatL2(
                dimension
            )

            index.add(
                np.array(embeddings)
            )

            st.session_state.index = index
            st.session_state.texts = texts
            st.session_state.pages = pages

        st.sidebar.success(
            "PDF processed successfully!"
        )

# ASK QUESTIONS

if "index" in st.session_state:

    question = st.chat_input(
        "Ask a question..."
    )

    if question:

        with st.chat_message("user"):
            st.write(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        model = SentenceTransformer(
            "all-MiniLM-L6-v2",
            local_files_only=True
        )

        question_embedding = model.encode(
            [question]
        )

        distances, indices = (
            st.session_state.index.search(
                np.array(question_embedding),
                k=3
            )
        )

        retrieved_chunks = []
        retrieved_pages = []

        for i in indices[0]:

            retrieved_chunks.append(
                st.session_state.texts[i]
            )

            retrieved_pages.append(
                st.session_state.pages[i]
            )

        context = "\n\n".join(
            retrieved_chunks
        )

        prompt = f"""
You are a helpful assistant.

Use the retrieved context and previous conversation
to answer the user's question.

Context:
{context}

Question:
{question}
"""

        conversation = []

        for msg in st.session_state.messages[-6:]:

            conversation.append(
                {
                    "role": msg["role"],
                    "content": msg["content"]
                }
            )

        conversation.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.spinner("Thinking..."):

            response = chat(
                model="llama3",
                messages=conversation
            )

        answer = response["message"]["content"]

        with st.chat_message("assistant"):
            st.write(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.subheader("📖 Sources")

        for i, (chunk, page) in enumerate(
            zip(
                retrieved_chunks,
                retrieved_pages
            ),
            start=1
        ):

            with st.expander(
                f"Source {i} - Page {page + 1}"
            ):
                st.write(chunk)

else:

    st.info(
        "Upload and process a PDF to start chatting."
    )
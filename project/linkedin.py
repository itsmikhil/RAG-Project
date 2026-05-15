import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_mistralai import MistralAIEmbeddings
from langchain_mistralai import ChatMistralAI

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Streamlit page settings
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Chat with Your PDF")

st.write("Upload a PDF and ask questions from it.")

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

# Run only after PDF upload
if uploaded_file is not None:

    with st.spinner("Processing PDF..."):

        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.read())

            temp_pdf_path = temp_file.name

        # Load PDF
        loader = PyPDFLoader(temp_pdf_path)

        docs = loader.load()

        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        texts = text_splitter.split_documents(docs)

        # Embedding model
        embeddings = MistralAIEmbeddings(
            model="mistral-embed"
        )

        # Temporary vector DB
        vector_store = Chroma.from_documents(
            documents=texts,
            embedding=embeddings
        )

        # Retriever
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        # Store retriever in session
        st.session_state.retriever = retriever

    st.success("PDF processed successfully!")

# Ask questions only after PDF is processed
if "retriever" in st.session_state:

    query = st.text_input(
        "Ask a question from the PDF"
    )

    if query:

        with st.spinner("Thinking..."):

            retriever = st.session_state.retriever

            # Retrieve relevant chunks
            docs = retriever.invoke(query)

            # Create context
            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # LLM
            llm = ChatMistralAI(
                model="mistral-small-2506"
            )

            # Prompt
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say:
"I could not find the answer in the document."
"""
                    ),
                    (
                        "human",
                        """Context:
{context}

Question:
{question}
"""
                    )
                ]
            )

            # Create final prompt
            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            # Generate response
            response = llm.invoke(final_prompt)

            # Display answer
            st.subheader("Answer")

            st.write(response.content)

            # Show retrieved chunks
            with st.expander("Retrieved Chunks"):

                for i, doc in enumerate(docs):

                    st.write(f"Chunk {i+1}")

                    st.write(doc.page_content)

                    st.divider()
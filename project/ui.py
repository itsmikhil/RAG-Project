import os
from dotenv import load_dotenv
import streamlit as st

from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# Load env variables
load_dotenv()

# Streamlit page settings
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("📄 RAG Chatbot")
st.write("Ask questions from your PDF")

# Embedding model
embeddings = MistralAIEmbeddings(
    model="mistral-embed"
)

# Load vector DB
vector_store = Chroma(
    collection_name="example_collection",
    persist_directory="../chroma_langchain_db",
    embedding_function=embeddings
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
say: "I could not find the answer in the document."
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

# User input
query = st.text_input("Ask a question")

# Button
if st.button("Submit"):

    if query:

        with st.spinner("Searching document..."):

            # Retrieve docs
            docs = retriever.invoke(query)

            # Create context
            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # Final prompt
            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            # LLM response
            response = llm.invoke(final_prompt)

            # Show answer
            st.subheader("Answer")
            st.write(response.content)

            # Expandable source chunks
            with st.expander("Retrieved Chunks"):

                for i, doc in enumerate(docs):

                    st.write(f"Chunk {i+1}")
                    st.write(doc.page_content)
                    st.divider()
# here we are using mistral ai embedding model ans storing it in chroma vector database
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

api_key = os.getenv("MISTRAL_API_KEY")

loader = PyPDFLoader("../GRU.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

texts = text_splitter.split_documents(docs)

embeddings = MistralAIEmbeddings(
    model="mistral-embed"
)

vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="../chroma_langchain_db",
)

vector_store.add_documents(texts)

print("Documents embedded and stored successfully!")
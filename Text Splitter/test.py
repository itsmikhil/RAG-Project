# Most of the embedding models and language model have a context
# window and they cannot take infinite tokens at the same time so for
# that we have to use the text splitting.
# here we are using RecursiveCharacterTextSplitter from all types of splitting beacuse this is fastest
# in this recursive type it divides the data in this order ["\n\n", "\n", " ", ""]
# \n\n mean 2 new line character
# pehle divide by \n\n fir by \n fir by " " fir by "" 
# it divides till a level jab tak mentioned chunk size mil jaye


from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader("../GRU.pdf")

docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)
texts=text_splitter.split_documents(docs)
print(texts)
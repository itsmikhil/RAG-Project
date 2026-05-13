# accepting data in form of pdf format
# here GRU is of 15 pages thats why len(docs) comes out to be 15
# docs is list of 15 elements , each of which is called document
# each element(document) has metadata and page_content
#here we are resolving pdf based input
from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader("../GRU.pdf")

docs=loader.load()

print(docs[0].page_content);

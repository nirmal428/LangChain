from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader

loadder = PyMuPDFLoader('DocumentLoaders\sub.pdf')

docs = loadder.load()


splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap =0,
    separator=''
)

result = splitter.split_documents(docs)
print(result[0].page_content)


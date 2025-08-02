from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter

with open("documents/kt_faq_sample.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

text_split = CharacterTextSplitter(chunk_size = 300, chunk_overlap = 30)
docs = text_split.create_documents([raw_text])

embedding = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(docs, embedding)

db.save_local("faiss_kt_faq")
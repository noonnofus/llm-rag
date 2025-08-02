from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def build_prompt_with_rag(usr_input):
    embedding = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local("faiss_kt_faq", embedding, allow_dangerous_deserialization=True)

    retrieved_docs = db.similarity_search_with_score(usr_input, k=3)
    _, top_score = retrieved_docs[0]

    if top_score < 0.75:
        context = "\n\n".join([doc.page_content for doc, _ in retrieved_docs])
        return f"""### Instruction:
        {usr_input}

        ### Context:
        {context}

        ### Response:"""
    else:
        return f"""### Instruction:
        {usr_input}

        ### Response:"""
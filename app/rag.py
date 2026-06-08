import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_PATH = "chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1",
    model_kwargs={"trust_remote_code": True}
)


def ingest_pdf(pdf_path: str, doc_id: str) -> int:
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=doc_id,
        persist_directory=CHROMA_PATH
    )

    return len(chunks)


def query_rag(doc_id: str, question: str) -> dict:
    vectorstore = Chroma(
        collection_name=doc_id,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )

    source_docs = vectorstore.similarity_search(question, k=5)

    context = "\n\n".join(doc.page_content for doc in source_docs)

    prompt = (
        "Answer the question using ONLY the context below.\n"
        "If the answer is not in the context, say 'Not found in document.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )
    answer = llm.invoke(prompt).content

    return {
        "answer": answer,
        "sources": [doc.page_content[:200] for doc in source_docs]
    }

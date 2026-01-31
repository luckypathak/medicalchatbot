import os
from typing import List
# NEW (LangChain v1.0+): Core types live in langchain_core
from langchain_core.documents import Document
# NEW: Loaders have moved to langchain_community
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
# NEW: Splitters now live in their own dedicated package
from langchain_text_splitters import RecursiveCharacterTextSplitter
# NEW: HuggingFace integrations have their own package
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader
def load_pdf_files(data_path: str):
    """
    Load all PDF files from a directory and return a list of Document objects.
    """
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents

def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Cleans metadata to keep only 'source' to save space in the vector database.
    """
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src}
            )
        )
    return minimal_docs

def text_split(minimal_docs: List[Document]):
    """
    Splits documents into smaller chunks for better retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20,
    )
    texts_chunk = text_splitter.split_documents(minimal_docs)
    return texts_chunk

def download_embeddings():
    """
    Returns the 768-dimension embedding model (MPNet).
    Perfectly matches a 768-dim Pinecone index.
    """
    model_name = "sentence-transformers/all-mpnet-base-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings



def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def is_likely_medical_text(text: str) -> bool:
    medical_keywords = [
        "patient", "diagnosis", "report", "lab", "test",
        "blood", "urine", "cholesterol", "glucose",
        "hemoglobin", "mg/dl", "reference range",
        "clinical", "hospital", "medical"
    ]

    text_lower = text.lower()
    hits = sum(1 for kw in medical_keywords if kw in text_lower)

    return hits >= 3

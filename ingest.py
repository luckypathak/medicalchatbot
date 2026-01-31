import os
from dotenv import load_dotenv

load_dotenv()


from langchain_pinecone import PineconeVectorStore
from src.helper import (
    load_pdf_files,
    filter_to_minimal_docs,
    text_split,
    download_embeddings
)

DATA_PATH = "data"
INDEX_NAME = "medical-chatbot"

def main():
    print("📄 Loading PDFs...")
    docs = load_pdf_files(DATA_PATH)
    print(f"Loaded {len(docs)} pages")

    print("🧹 Cleaning metadata...")
    minimal_docs = filter_to_minimal_docs(docs)

    print("✂️ Splitting into chunks...")
    chunks = text_split(minimal_docs)
    print(f"Total chunks: {len(chunks)}")

    print("🧠 Creating embeddings...")
    embeddings = download_embeddings()

    print("⬆️ Upserting into Pinecone (adding data)...")
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME
    )

    print("✅ PDFs successfully added to Pinecone")

if __name__ == "__main__":
    main()

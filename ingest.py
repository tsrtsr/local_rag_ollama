import os
import argparse
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_PATH = "./data"
CHROMA_PATH = "./chroma_db"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database")
    args = parser.parse_args()

    if args.reset:
        print("✨ Clearing Database")
        if os.path.exists(CHROMA_PATH):
            # ChromaDB persistence is just a folder
            import shutil
            shutil.rmtree(CHROMA_PATH)

    # 1. Load Documents
    print("Loading documents...")
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        
    # Load .txt and .pdf
    # simple directory loader for now
    loader = DirectoryLoader(DATA_PATH, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    pdf_loader = DirectoryLoader(DATA_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents.extend(pdf_loader.load())
    
    if not documents:
        print("No documents found in ./data")
        return

    print(f"Loaded {len(documents)} documents")

    # 2. Split Text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Embed & Store
    print("Creating embeddings... (this may take a moment)")
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create or update vector store
    db = Chroma(
        persist_directory=CHROMA_PATH, 
        embedding_function=embedding_function
    )
    
    # Add to DB
    # Storing in batches can be safer for large datasets, but simple for now
    db.add_documents(chunks)
    print("✅ Documents saved to ChromaDB")

if __name__ == "__main__":
    main()

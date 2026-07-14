import os
import json
import uuid
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_chroma import Chroma

# Load environment variables from .env
load_dotenv()

def get_embeddings(force_local=True):
    openai_key = os.getenv("OPENAI_API_KEY")
    if force_local or not openai_key or openai_key == "your_openai_api_key_here":
        print("\n--> [Config] Using FREE local HuggingFace Embeddings ('paraphrase-multilingual-MiniLM-L12-v2')...")
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'}
        )
    else:
        print("\n--> [Config] Using OpenAI Embeddings (text-embedding-3-small)...")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")

def main():
    docs_path = "raw_bhashini_docs_v2.json"
    if not os.path.exists(docs_path):
        print(f"Error: {docs_path} not found. Please run scrape_bhashini.py first.")
        return

    print(f"Loading document segments from: {docs_path}")
    with open(docs_path, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    print(f"Loaded {len(raw_docs)} pages.")

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    # 600-800 tokens is roughly 2400-3200 characters. We'll use 2800 chunk size and 600 overlap.
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2800,
        chunk_overlap=600,
        add_start_index=True,
        # Default separators prioritize \n\n, \n, " ", "". 
        # By providing this list, we avoid breaking mid-table by making sure table structures (which use '\n' inside, but not usually '\n\n') 
        # stay intact unless they exceed 2800 characters.
        separators=["\n\n", "\n", " ", ""]
    )

    parent_docs_store = {}
    all_child_splits = []

    print("Splitting documents hierarchically...")
    for doc_item in raw_docs:
        text = doc_item["content"]
        base_metadata = {
            "source": doc_item["url"],
            "topic": doc_item["title"],
            "segment_name": doc_item["title"],
            "segment_id": str(uuid.uuid4())
        }
        
        # 1. Split into parent chunks by markdown headers
        parent_splits = markdown_splitter.split_text(text)
        
        if not parent_splits:
            parent_splits = [Document(page_content=text, metadata={})]

        for p_doc in parent_splits:
            parent_id = str(uuid.uuid4())
            # Merge base metadata with header metadata (which acts as the parent section heading)
            p_metadata = {**base_metadata, **p_doc.metadata, "parent_id": parent_id}
            
            # Store the parent document text
            parent_docs_store[parent_id] = {
                "page_content": p_doc.page_content,
                "metadata": p_metadata
            }
            
            # 2. Split into child chunks
            child_docs = child_splitter.split_documents([Document(page_content=p_doc.page_content, metadata=p_metadata)])
            all_child_splits.extend(child_docs)

    print(f"Created {len(parent_docs_store)} parent chunks and {len(all_child_splits)} child chunks.")

    parent_docs_path = "parent_docs_v3.json"
    with open(parent_docs_path, "w", encoding="utf-8") as f:
        json.dump(parent_docs_store, f, ensure_ascii=False, indent=2)
    print(f"Saved parent documents to {parent_docs_path}")

    embeddings = get_embeddings()

    db_dir = "./chroma_db_v3"
    print(f"Indexing child chunks and saving Chroma DB to: {db_dir}...")
    
    db = Chroma.from_documents(
        documents=all_child_splits,
        embedding=embeddings,
        persist_directory=db_dir
    )
    
    print(f"\n[SUCCESS] Ingestion completed. Vector database is ready at {db_dir}!")

if __name__ == "__main__":
    main()

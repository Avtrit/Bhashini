import os
import json
import argparse
import uuid
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_chroma import Chroma

# Load environment variables from .env
load_dotenv()

def get_embeddings(force_local=True):
    """
    Get embedding model. If OPENAI_API_KEY is available and not a placeholder,
    uses OpenAI text-embedding-3-small. Otherwise, falls back to a lightweight, 
    free local HuggingFace model.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    if force_local or not openai_key or openai_key == "your_openai_api_key_here":
        print("\n--> [Config] Using FREE local HuggingFace Embeddings ('paraphrase-multilingual-MiniLM-L12-v2')...")
        print("    (Note: The model will be downloaded automatically if not present locally.)")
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
    parser = argparse.ArgumentParser(description="Ingest Bhashini API documentation segments into Chroma DB.")
    parser.parse_args()

    segments_path = os.path.join("docs", "bhashini_segments.json")
    if not os.path.exists(segments_path):
        print(f"Error: {segments_path} not found. Please run segment_chunks.py or check the docs directory.")
        return

    print(f"Loading document segments from: {segments_path}")
    with open(segments_path, "r", encoding="utf-8") as f:
        segments = json.load(f)

    print(f"Loaded {len(segments)} document segments.")

    # We will use MarkdownHeaderTextSplitter to create parent chunks
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    # We will use RecursiveCharacterTextSplitter for child chunks
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=70,
        add_start_index=True
    )

    parent_docs_store = {}
    all_child_splits = []

    print("Splitting documents hierarchically...")
    for segment in segments:
        text = segment["text"]
        base_metadata = {
            "source": ", ".join(segment["metadata"].get("pages_used", [])),
            "topic": segment["metadata"].get("document_topic", "General"),
            "segment_name": segment.get("segment_name", "Unknown"),
            "segment_id": segment.get("id", str(uuid.uuid4()))
        }
        
        # 1. Split into parent chunks by markdown headers
        parent_splits = markdown_splitter.split_text(text)
        
        # If markdown splitter didn't find any headers, it returns one large chunk.
        if not parent_splits:
            parent_splits = [Document(page_content=text, metadata={})]

        for p_doc in parent_splits:
            parent_id = str(uuid.uuid4())
            # Merge base metadata with header metadata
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

    # Save parent docs to local JSON file
    parent_docs_path = "parent_docs.json"
    with open(parent_docs_path, "w", encoding="utf-8") as f:
        json.dump(parent_docs_store, f, ensure_ascii=False, indent=2)
    print(f"Saved parent documents to {parent_docs_path}")

    # Select embedding model
    embeddings = get_embeddings()

    # Create and persist Vector Store
    db_dir = "./chroma_db_v2"
    print(f"Indexing child chunks and saving Chroma DB to: {db_dir}...")
    
    # Initialize Chroma Vectorstore and persist it
    db = Chroma.from_documents(
        documents=all_child_splits,
        embedding=embeddings,
        persist_directory=db_dir
    )
    
    print(f"\n[SUCCESS] Ingestion completed. Vector database is ready at {db_dir}!")

if __name__ == "__main__":
    main()

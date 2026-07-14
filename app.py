import os
import json
import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import numpy as np
import pickle

# Load environment variables
load_dotenv()

app = FastAPI(title="Bhashini Doc Assistant API")

# Check vector database directory
DB_DIR = "./chroma_db_v3"
if not os.path.exists(DB_DIR) or not os.listdir(DB_DIR):
    print(f"Warning: Vector store directory '{DB_DIR}' is empty or does not exist.")
    print("Please run 'python ingest.py' first to build the database.")

parent_docs_path = "parent_docs_v3.json"
parent_docs = {}
if os.path.exists(parent_docs_path):
    with open(parent_docs_path, "r", encoding="utf-8") as f:
        parent_docs = json.load(f)
else:
    print(f"Warning: '{parent_docs_path}' is missing.")

intent_routing_path = "greetings.json"
intent_routes = {}
if os.path.exists(intent_routing_path):
    with open(intent_routing_path, "r", encoding="utf-8") as f:
        intent_routes = json.load(f)
else:
    print(f"Warning: '{intent_routing_path}' is missing. Fast-path routing will be disabled.")

# Initialize CrossEncoder for re-ranking
print("--> Loading CrossEncoder for re-ranking...")
try:
    from sentence_transformers import CrossEncoder
    cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
except ImportError:
    print("Warning: sentence-transformers not found. Re-ranking will be skipped.")
    cross_encoder = None

# Initialize BM25 index from the same child chunks in ChromaDB
print("--> Building BM25 index from ChromaDB child chunks...")
bm25_index = None
bm25_corpus_docs = []  # parallel list of Document objects matching BM25 corpus order
try:
    from rank_bm25 import BM25Okapi
    # Load embeddings to open ChromaDB
    from langchain_community.embeddings import HuggingFaceEmbeddings
    _init_embeddings = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': 'cpu'}
    )
    _init_vs = Chroma(persist_directory=DB_DIR, embedding_function=_init_embeddings)
    # Get ALL documents from ChromaDB
    _all_data = _init_vs.get(include=["documents", "metadatas"])
    if _all_data and _all_data["documents"]:
        # Build Document objects and tokenized corpus
        _tokenized_corpus = []
        for doc_text, doc_meta in zip(_all_data["documents"], _all_data["metadatas"]):
            bm25_corpus_docs.append(Document(page_content=doc_text, metadata=doc_meta or {}))
            _tokenized_corpus.append(doc_text.lower().split())
        bm25_index = BM25Okapi(_tokenized_corpus)
        print(f"    BM25 index built with {len(_tokenized_corpus)} chunks.")
    else:
        print("    Warning: ChromaDB returned no documents for BM25 indexing.")
    del _init_vs, _init_embeddings, _all_data  # free memory
except Exception as e:
    print(f"    Warning: BM25 index creation failed: {e}")
    bm25_index = None

# Helpers for embeddings and LLM
def get_embeddings(force_local=True):
    openai_key = os.getenv("OPENAI_API_KEY")
    if force_local or not openai_key or openai_key == "your_openai_api_key_here":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'}
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")

def get_llm(provider: str, model_name: str, temperature: float = 0.1):
    openai_key = os.getenv("OPENAI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    
    # Auto-detect if provider is "auto"
    if provider == "auto":
        if groq_key and groq_key != "your_groq_api_key_here":
            provider = "groq"
        elif openai_key and openai_key != "your_openai_api_key_here":
            provider = "openai"
        else:
            provider = "ollama"
            
    if provider == "groq":
        if not groq_key or groq_key == "your_groq_api_key_here":
            raise HTTPException(
                status_code=400, 
                detail="Groq API Key is missing or placeholder. Please set GROQ_API_KEY in your .env file."
            )
        from langchain_groq import ChatGroq
        model = model_name if model_name else "llama-3.3-70b-versatile"
        return ChatGroq(model=model, temperature=temperature)
    elif provider == "openai":
        if not openai_key or openai_key == "your_openai_api_key_here":
            raise HTTPException(
                status_code=400, 
                detail="OpenAI API Key is missing or placeholder. Please set OPENAI_API_KEY in your .env file."
            )
        from langchain_openai import ChatOpenAI
        # Use gpt-4o-mini as default for OpenAI
        model = model_name if model_name else "gpt-4o-mini"
        return ChatOpenAI(model=model, temperature=temperature)
    else:
        # Fallback / explicit Ollama
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            try:
                from langchain_community.chat_models import ChatOllama
            except ImportError:
                from langchain_community.chat_models.ollama import ChatOllama
                
        model = model_name if model_name else "llama3"
        return ChatOllama(model=model, temperature=temperature)

# Request / Response Schemas
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []
    provider: str = "auto"
    model: Optional[str] = None
    k: int = 4
    temperature: float = 0.1

class SourceDoc(BaseModel):
    topic: str
    source: str
    segment_name: str
    content: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceDoc]

# API Endpoints
@app.get("/api/settings")
def get_settings():
    openai_key = os.getenv("OPENAI_API_KEY")
    openai_available = bool(openai_key and openai_key != "your_openai_api_key_here")
    groq_key = os.getenv("GROQ_API_KEY")
    groq_available = bool(groq_key and groq_key != "your_groq_api_key_here")
    
    if groq_available:
        default_provider = "groq"
    elif openai_available:
        default_provider = "openai"
    else:
        default_provider = "ollama"
        
    return {
        "openai_available": openai_available,
        "groq_available": groq_available,
        "default_provider": default_provider,
        "default_openai_model": "gpt-4o-mini",
        "default_ollama_model": "llama3",
        "default_groq_model": "llama-3.3-70b-versatile"
    }

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    # =============================================
    # 0. INTENT ROUTING (Fast Path for casual talk)
    # =============================================
    msg_lower = req.message.strip().lower()
    # Remove basic punctuation for matching
    import re
    msg_clean = re.sub(r'[^\w\s]', '', msg_lower)
    word_count = len(msg_clean.split())
    
    # Only check short messages (e.g., under 15 words) to avoid false positives on long technical questions
    if intent_routes and word_count < 15:
        try:
            from rapidfuzz import fuzz
        except ImportError:
            fuzz = None
            print("Warning: rapidfuzz not installed. Falling back to exact match for intents.")
            
        for intent_name, intent_data in intent_routes.items():
            for pattern in intent_data.get("patterns", []):
                matched = False
                if fuzz:
                    if fuzz.ratio(msg_clean, pattern) >= 80:
                        matched = True
                    # Also check if it starts with the pattern + space, for phrases
                    elif msg_clean.startswith(pattern + " "):
                        matched = True
                else:
                    if msg_clean == pattern or msg_clean.startswith(pattern + " "):
                        matched = True
                        
                if matched:
                    print(f"FAST-PATH ROUTING: Matched intent '{intent_name}' with pattern '{pattern}'")
                    async def fast_gen():
                        yield f"data: {json.dumps({'answer': intent_data['response'], 'sources': []})}\n\n"
                    return StreamingResponse(fast_gen(), media_type="text/event-stream")

    # =============================================
    # FULL RAG PIPELINE
    # =============================================
    try:
        embeddings = get_embeddings()
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        # Fetch top 20 from vector search for RRF fusion
        chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initialize vector store: {str(e)}. Make sure ingestion was run."
        )

    # =============================================
    # HYBRID RETRIEVAL: Vector + BM25 → RRF → CrossEncoder
    # =============================================
    start_time = time.time()
    try:
        # --- Stage A: Vector similarity search (top 20) ---
        vector_docs = chroma_retriever.invoke(req.message)
        vec_time = time.time() - start_time

        # --- Stage B: BM25 keyword search (top 20) ---
        bm25_docs = []
        if bm25_index and bm25_corpus_docs:
            query_tokens = req.message.lower().split()
            bm25_scores = bm25_index.get_scores(query_tokens)
            # Get top 20 indices by BM25 score
            top_bm25_indices = np.argsort(bm25_scores)[::-1][:20]
            bm25_docs = [bm25_corpus_docs[i] for i in top_bm25_indices if bm25_scores[i] > 0]
        bm25_time = time.time() - start_time - vec_time

        # --- Stage C: RRF Fusion ---
        RRF_K = 60  # standard RRF constant

        # Build rank maps: doc content -> rank (1-indexed)
        vec_rank_map = {}
        for rank, doc in enumerate(vector_docs, start=1):
            key = doc.page_content
            if key not in vec_rank_map:
                vec_rank_map[key] = rank

        bm25_rank_map = {}
        for rank, doc in enumerate(bm25_docs, start=1):
            key = doc.page_content
            if key not in bm25_rank_map:
                bm25_rank_map[key] = rank

        # Collect all unique candidate docs
        all_candidates = {}  # content -> Document
        for doc in vector_docs:
            all_candidates[doc.page_content] = doc
        for doc in bm25_docs:
            if doc.page_content not in all_candidates:
                all_candidates[doc.page_content] = doc

        # Compute RRF scores
        rrf_scored = []
        for content, doc in all_candidates.items():
            vec_rank = vec_rank_map.get(content, None)
            bm25_rank = bm25_rank_map.get(content, None)
            score = 0.0
            if vec_rank is not None:
                score += 1.0 / (RRF_K + vec_rank)
            if bm25_rank is not None:
                score += 1.0 / (RRF_K + bm25_rank)
            rrf_scored.append((score, doc))

        # Sort by RRF score descending, take top 15 for cross-encoder
        rrf_scored.sort(key=lambda x: x[0], reverse=True)
        rrf_top = [doc for score, doc in rrf_scored[:15]]
        rrf_time = time.time() - start_time - vec_time - bm25_time

        # --- Diagnostic logging ---
        print(f"\n{'='*60}")
        print(f"RETRIEVAL DIAGNOSTICS for: \"{req.message[:60]}...\"")
        print(f"{'='*60}")
        print(f"  Vector search: {len(vector_docs)} results in {vec_time:.3f}s")
        print(f"  BM25 search:   {len(bm25_docs)} results in {bm25_time:.3f}s")
        print(f"  RRF candidates: {len(all_candidates)} unique, top 15 selected")

        # Log top 5 from each method for comparison
        print(f"\n  --- Vector-only Top 5 ---")
        for i, doc in enumerate(vector_docs[:5]):
            snippet = doc.page_content[:80].replace('\n', ' ')
            print(f"    V{i+1}: {snippet}...")
        print(f"\n  --- BM25-only Top 5 ---")
        for i, doc in enumerate(bm25_docs[:5]):
            snippet = doc.page_content[:80].replace('\n', ' ')
            print(f"    B{i+1}: {snippet}...")
        print(f"\n  --- RRF-fused Top 5 (before cross-encoder) ---")
        for i, (score, doc) in enumerate(rrf_scored[:5]):
            snippet = doc.page_content[:80].replace('\n', ' ')
            in_vec = "V" if doc.page_content in vec_rank_map else "-"
            in_bm25 = "B" if doc.page_content in bm25_rank_map else "-"
            print(f"    R{i+1} [{in_vec}{in_bm25}] score={score:.5f}: {snippet}...")

        # --- Stage D: CrossEncoder re-ranking on RRF top 15 ---
        if cross_encoder and rrf_top:
            pairs = [[req.message, doc.page_content] for doc in rrf_top]
            ce_scores = cross_encoder.predict(pairs)
            ce_scored = list(zip(ce_scores, rrf_top))
            ce_scored.sort(key=lambda x: x[0], reverse=True)
            child_docs = [doc for score, doc in ce_scored[:req.k]]
            print(f"\n  --- CrossEncoder re-ranked Top {req.k} (final) ---")
            for i, (score, doc) in enumerate(ce_scored[:req.k]):
                snippet = doc.page_content[:80].replace('\n', ' ')
                print(f"    CE{i+1} score={score:.4f}: {snippet}...")
        else:
            child_docs = rrf_top[:req.k]

        total_retrieval_time = time.time() - start_time
        print(f"\n  Total retrieval latency: {total_retrieval_time:.3f}s")
        print(f"{'='*60}\n")

        # --- Stage E: Bypass Parent Chunks (Feed Dense Child Chunks to LLM) ---
        # Parent chunks were too large (avg 36k chars), causing 'lost in the middle' syndrome.
        # We now pass the highly-specific child chunks directly to the LLM.
        parent_docs_retrieved = child_docs

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during retrieval: {str(e)}"
        )

    # Format retrieved docs for model context
    formatted_context_list = []
    sources = []
    for idx, doc in enumerate(parent_docs_retrieved):
        topic = doc.metadata.get("topic", "General")
        source_pages = doc.metadata.get("source", "Unknown")
        
        headers = []
        for h in ["Header 1", "Header 2", "Header 3"]:
            if h in doc.metadata:
                headers.append(doc.metadata[h])
        header_str = " > ".join(headers) if headers else doc.metadata.get("segment_name", "Unknown")
        
        content = doc.page_content.strip()
        
        formatted_context_list.append(
            f"--- Document segment {idx+1} (Topic: {topic} | Path: {header_str} | Pages: {source_pages}) ---\n{content}"
        )
        sources.append(SourceDoc(
            topic=topic,
            source=source_pages,
            segment_name=header_str,
            content=content
        ))
    
    context_str = "\n\n".join(formatted_context_list)

    # Format history for prompt
    history_str = ""
    for msg in req.history[-5:]: # Last 5 turns
        role_name = "User" if msg.role == "user" else "Assistant"
        history_str += f"{role_name}: {msg.content}\n"

    # Define prompt template
    prompt_template = """You are a highly helpful and precise technical support assistant for Bhashini APIs.
Use the following retrieved Bhashini API documentation context to answer the user's question.
If the exact answer isn't fully explicitly stated but can be logically inferred from the context, provide your best reasoned answer based on the context. If it's completely missing, then say you don't know based on the provided docs.
Keep technical instructions, endpoints, headers, and code payloads exact.
IMPORTANT: Always format any lists, models, or languages as bullet points using the '-' character for readability.

Note: Bhashini follows the ISO-639 series for language codes. For your reference, here are common Indic ISO-639 language codes supported:
- Assamese: as
- Bengali: bn
- Bodo: brx
- Dogri: doi
- English: en
- Gujarati: gu
- Hindi: hi
- Kannada: kn
- Kashmiri: ks
- Konkani: gom
- Maithili: mai
- Malayalam: ml
- Manipuri: mni
- Marathi: mr
- Nepali: ne
- Odia: or
- Punjabi: pa
- Sanskrit: sa
- Santali: sat
- Sindhi: sd
- Tamil: ta
- Telugu: te
- Urdu: ur

Retrieved Context:
{context}

Chat History:
{chat_history}

User Question: {input}
Answer:"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    # Get LLM
    try:
        llm = get_llm(req.provider, req.model, req.temperature)
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initialize LLM provider '{req.provider}' with model '{req.model}': {str(e)}"
        )

    # Run chain
    chain = prompt | llm | StrOutputParser()
    
    async def rag_gen():
        # First send the sources
        sources_dict = [s.dict() for s in sources]
        yield f"data: {json.dumps({'sources': sources_dict})}\n\n"
        
        try:
            async for chunk in chain.astream({
                "context": context_str,
                "chat_history": history_str,
                "input": req.message
            }):
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            
    return StreamingResponse(rag_gen(), media_type="text/event-stream")

# Serve Frontend static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Bhashini Chat Bot API is running."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

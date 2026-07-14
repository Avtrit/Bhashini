import json
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={'device': 'cpu'}
)
vs = Chroma(persist_directory="./chroma_db_v2", embedding_function=embeddings)

# Count total chunks
all_data = vs.get(include=["documents", "metadatas"])
total = len(all_data["documents"])
print(f"Total child chunks in ChromaDB: {total}")

# Check lengths
lengths = [len(d) for d in all_data["documents"]]
print(f"Avg child chunk: {sum(lengths)/len(lengths):.0f} chars")
print(f"Min: {min(lengths)}, Max: {max(lengths)}")

# Test a retrieval
results = vs.similarity_search_with_score("Bhashini language codes ISO standard", k=5)
print(f"\n=== Test Query: 'Bhashini language codes ISO standard' ===")
for doc, score in results:
    snippet = doc.page_content[:120].replace('\n', ' ')
    pid = doc.metadata.get('parent_id', 'none')
    print(f"  Score: {score:.4f} | parent_id: {pid[:8]}... | {snippet}...")

# Now check what the parent looks like for the top result
if results:
    top_pid = results[0][0].metadata.get('parent_id')
    if top_pid:
        with open('parent_docs.json', 'r', encoding='utf-8') as f:
            parents = json.load(f)
        if top_pid in parents:
            parent_content = parents[top_pid]['page_content']
            print(f"\n=== Parent chunk for top result ({len(parent_content)} chars) ===")
            print(parent_content[:500])
            print("...")

import requests
import time
import json

URL = "http://127.0.0.1:8000/api/chat"

test_queries = [
    "hi",
    "hello",
    "tell me a joke",
    "thanks",
    "List the Bhashini language codes and explain which code standard is followed"
]

for query in test_queries:
    print(f"\n--- Sending: '{query}' ---")
    start = time.time()
    resp = requests.post(URL, json={"message": query, "history": []})
    end = time.time()
    
    if resp.status_code == 200:
        data = resp.json()
        print(f"Latency: {end - start:.3f}s")
        print(f"Answer: {data['answer'][:150]}...")
        print(f"Sources used: {len(data['sources'])}")
    else:
        print(f"Error {resp.status_code}: {resp.text}")

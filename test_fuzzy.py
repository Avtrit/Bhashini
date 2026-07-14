import asyncio
from app import chat_endpoint, ChatRequest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

response = client.post(
    "/api/chat",
    json={"message": "tl me a jke"}
)
print("Fuzzy match response status:", response.status_code)
print("Response JSON:", response.json())

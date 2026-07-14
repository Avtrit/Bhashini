import sys
import re

with open("app.py", "r", encoding="utf-8") as f:
    content = f.read()

# 1. Add StreamingResponse to imports
content = content.replace(
    "from fastapi.responses import FileResponse",
    "from fastapi.responses import FileResponse, StreamingResponse"
)

# 2. Modify fast-path return
fast_path_old = """                    return ChatResponse(
                        answer=intent_data["response"],
                        sources=[] # No sources for fast-path responses
                    )"""
fast_path_new = """                    async def fast_gen():
                        yield f"data: {json.dumps({'answer': intent_data['response'], 'sources': []})}\\n\\n"
                    return StreamingResponse(fast_gen(), media_type="text/event-stream")"""
content = content.replace(fast_path_old, fast_path_new)

# 3. Modify RAG chain execution to stream
rag_old = """    try:
        answer = await chain.ainvoke({
            "context": context_str,
            "chat_history": history_str,
            "input": req.message
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}"
        )

    return ChatResponse(answer=answer, sources=sources)"""

rag_new = """    async def rag_gen():
        # First send the sources
        sources_dict = [s.dict() for s in sources]
        yield f"data: {json.dumps({'sources': sources_dict})}\\n\\n"
        
        try:
            async for chunk in chain.astream({
                "context": context_str,
                "chat_history": history_str,
                "input": req.message
            }):
                yield f"data: {json.dumps({'chunk': chunk})}\\n\\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\\n\\n"
            
    return StreamingResponse(rag_gen(), media_type="text/event-stream")"""

content = content.replace(rag_old, rag_new)

with open("app.py", "w", encoding="utf-8") as f:
    f.write(content)
print("app.py successfully refactored for SSE streaming!")

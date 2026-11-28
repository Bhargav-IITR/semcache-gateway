import uvicorn
import asyncio

if __name__ == "__main__":
    uvicorn.run("mock_llm:app", host="0.0.0.0", port=8080, reload=False)
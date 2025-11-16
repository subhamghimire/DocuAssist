from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from ingest import ingest
from rag import rag_answer

load_dotenv()

app = FastAPI()

class QueryRequest(BaseModel):
    question: str

@app.post("/ingest")
def api_ingest():
    try:
        ingest()
        return {"status": "ok", "message": "Ingest completed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
def api_query(req: QueryRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question missing")
    ans = rag_answer(req.question)
    return {"answer": ans}

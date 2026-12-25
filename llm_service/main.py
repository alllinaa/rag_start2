import os
from fastapi import FastAPI
from pydantic import BaseModel

LLM_NAME = os.getenv("LLM_NAME", "Qwen/Qwen2.5-1.5B-Instruct")

app = FastAPI(title="LLM service")

_llm = None


class GenerateRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    max_new_tokens: int = 150


class GenerateResponse(BaseModel):
    text: str


def get_llm():
    global _llm
    if _llm is None:
        from answer import LocalLLM
        _llm = LocalLLM()
    return _llm


@app.get("/health")
def health():
    return {"status": "ok", "model": LLM_NAME}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    llm = get_llm()
    text = llm.generate(req.system_prompt, req.user_prompt)
    return GenerateResponse(text=text)
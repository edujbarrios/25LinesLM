"""Local, non-streaming OpenAI-style adapter. No retrieval or fact lookup."""
import os
import time
import uuid
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from .core import LM

class Message(BaseModel):
    role: Literal["user"]
    content: str = Field(min_length=1)

class Request(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=1)
    temperature: Literal[0] = 0
    max_tokens: int = Field(default=128, ge=1, le=1024)
    stream: Literal[False] = False

def create_app(model: LM, model_id: str = "25lineslm-geo") -> FastAPI:
    app = FastAPI(title="25LinesLM")
    model.cpu().eval()
    lock = Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "created": 0, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(body: Request):
        if body.model != model_id:
            raise HTTPException(404, "Unknown model")
        prompt = body.messages[0].content.rstrip()
        if not prompt or "\x00" in prompt:
            raise HTTPException(400, "A nonempty text prompt is required")
        if not prompt.endswith(">"):
            prompt += " >"
        if len(prompt.encode()) > model.pos.num_embeddings:
            raise HTTPException(400, "Prompt exceeds byte context")
        with lock:
            output = model.generate(prompt, steps=body.max_tokens)
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion", "created": int(time.time()), "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": output}, "finish_reason": "length"}],
        }

    return app

def app_factory():
    torch.set_num_threads(int(os.environ.get("LINESLM_THREADS", "3")))
    checkpoint = torch.load(Path(os.environ.get("LINESLM_CHECKPOINT", "runs/geo/geo.pt")), map_location="cpu", weights_only=True)
    model = LM(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return create_app(model)

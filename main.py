"""Minimal OpenAI-compatible chat server backed by Hugging Face transformers."""

import argparse
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline

app = FastAPI(title="transformer-server")

# Populated at startup via --model CLI arg.
_pipe = None
_model_id: str = ""


# ---------------------------------------------------------------------------
# Request / response schemas (OpenAI-compatible subset)
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = ""
    messages: list[Message]
    max_tokens: int = Field(default=512, alias="max_tokens")
    temperature: float = 0.7
    stream: bool = False

    model_config = {"populate_by_name": True}


class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "transformers"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/v1/models", response_model=ModelList)
def list_models():
    return ModelList(data=[ModelCard(id=_model_id)])


@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat_completions(req: ChatRequest):
    if _pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if req.stream:
        raise HTTPException(status_code=400, detail="Streaming not supported")

    messages = [m.model_dump() for m in req.messages]

    result = _pipe(
        messages,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        do_sample=req.temperature > 0,
    )

    # transformers returns the full conversation history; grab the last turn.
    generated = result[0]["generated_text"]
    if isinstance(generated, list):
        reply = generated[-1]["content"]
    else:
        reply = str(generated)

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model=_model_id,
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=reply),
                finish_reason="stop",
            )
        ],
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    global _pipe, _model_id

    parser = argparse.ArgumentParser(description="OpenAI-compatible transformers server")
    parser.add_argument(
        "--model",
        default="microsoft/Phi-3-mini-4k-instruct",
        help="Hugging Face model ID or local path",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    _model_id = args.model
    print(f"Loading model: {_model_id}")
    _pipe = pipeline("text-generation", model=_model_id, device_map="auto")
    print("Model loaded — starting server")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

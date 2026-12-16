"""Single-process Transformers BGE-M3 dense embeddings for local DSW clients."""

import argparse
import base64
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer


class EmbeddingsRequest(BaseModel):
    model: Literal["BAAI/bge-m3"]
    input: str | list[str] = Field(min_length=1)
    encoding_format: Literal["float", "base64"] = "float"


def create_app(weights: Path, device: str) -> FastAPI:
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModel.from_pretrained(weights, local_files_only=True, dtype=dtype)
    model.to(device).eval()
    app = FastAPI()

    @app.post("/v1/embeddings")
    async def embed(request: EmbeddingsRequest):
        # Run one batch at a time on the shared GPU. Never replicate model weights.
        texts = [request.input] if isinstance(request.input, str) else request.input
        if len(texts) > 8:
            raise HTTPException(400, "Send at most 8 texts per batch")
        inputs = tokenizer(texts, padding=True, return_tensors="pt")
        if inputs.input_ids.shape[1] > 8192:
            raise HTTPException(400, "BGE-M3 input exceeds 8192 tokens")
        tokens = int(inputs.attention_mask.sum())
        with torch.inference_mode():
            hidden = model(**inputs.to(device)).last_hidden_state
            dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=1)
            if request.encoding_format == "base64":
                vectors = [
                    base64.b64encode(row.tobytes()).decode("ascii")
                    for row in dense.cpu().numpy().astype("<f4", copy=False)
                ]
            else:
                vectors = dense.tolist()
        return dict(
            object="list",
            model=request.model,
            data=[dict(object="embedding", index=i, embedding=v) for i, v in enumerate(vectors)],
            usage=dict(prompt_tokens=tokens, total_tokens=tokens),
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    uvicorn.run(create_app(args.weights, args.device), host="127.0.0.1", port=18081)

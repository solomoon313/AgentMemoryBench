"""Independent Transformers BGE cross-encoder service for DSW."""

import argparse
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Request(BaseModel):
    model: Literal["BAAI/bge-reranker-v2-m3"]
    query: str
    documents: list[str] = Field(min_length=1, max_length=30)


def create_app(weights: Path, device: str) -> FastAPI:
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        weights, local_files_only=True, dtype=torch.float32 if device == "cpu" else torch.bfloat16
    )
    model.to(device).eval()
    app = FastAPI()

    @app.post("/v1/rerank")
    async def rerank(request: Request):
        scores = []
        tokens = 0
        with torch.inference_mode():
            for start in range(0, len(request.documents), 4):
                docs = request.documents[start : start + 4]
                inputs = tokenizer(
                    [request.query] * len(docs),
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                )
                tokens += int(inputs.attention_mask.sum())
                scores.extend(
                    model(**inputs.to(device)).logits.flatten().float().sigmoid().tolist()
                )
        return dict(
            results=[
                dict(index=i, relevance_score=scores[i])
                for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            ],
            usage=dict(total_tokens=tokens),
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    uvicorn.run(create_app(args.weights, args.device), host="127.0.0.1", port=18082)


"""Client helper to query the VLLM embedding server via the OpenAI embeddings API."""

from __future__ import annotations

import argparse
import json
import os
from typing import Iterable, Sequence

import numpy as np
import requests

DEFAULT_API_URL = "http://localhost:8000/v1/embeddings"


def _normalize_inputs(texts: Sequence[str] | str) -> tuple[list[str], bool]:
    if isinstance(texts, str):
        return [texts], True
    if isinstance(texts, Iterable):
        normalized = [str(item) for item in texts]
        return normalized, len(normalized) == 1
    raise TypeError("inputs must be a string or an iterable of strings")


def fetch_embeddings(
    texts: Sequence[str] | str,
    *,
    model: str,
    api_url: str = DEFAULT_API_URL,
    api_key: str | None = None,
) -> np.ndarray:
    """Return embeddings for the provided texts as a NumPy array."""

    payload_texts, single_input = _normalize_inputs(texts)
    model_name = model
    token = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    response = requests.post(
        api_url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        data=json.dumps({"model": model_name, "input": payload_texts}),
        timeout=60,
    )
    response.raise_for_status()
    body = response.json()
    if "data" not in body:
        raise ValueError(f"Unexpected response: {body}")

    vectors = [item["embedding"] for item in body["data"]]
    embeddings = np.array(vectors, dtype=float)
    return embeddings if not single_input else embeddings[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the local VLLM embedding server.")
    parser.add_argument("texts", nargs="+", help="One or more texts to encode.")
    parser.add_argument("--model", required=True, help="Model name to use for embeddings.")
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help="Embeddings endpoint (default: %(default)s)",
    )
    parser.add_argument("--api-key", help="API key (defaults to OPENAI_API_KEY or 'EMPTY').")
    args = parser.parse_args()

    embeddings = fetch_embeddings(
        args.texts,
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
    )
    print(f"Embeddings shape: {embeddings.shape}")
    print(embeddings)


if __name__ == "__main__":
    main()

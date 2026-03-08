"""Client library for querying and evaluating LLM servers (vLLM or Ollama)."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import evaluate
import pandas as pd
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
VLLM_URL = "http://localhost:8001/v1/completions"


class LLM:
    """Minimal client for querying LLM servers.

    Supports both Ollama and vLLM backends with a unified interface.
    """

    def __init__(
        self,
        *,
        model: str = "llama3",
        provider: str = "ollama",
        ollama_url: str = OLLAMA_URL,
        vllm_url: str = VLLM_URL,
        session: requests.Session | None = None,
    ) -> None:
        """Initialize the LLM client.

        Args:
            model: Model name to use
            provider: Either "ollama" or "vllm"
            ollama_url: Ollama API endpoint
            vllm_url: vLLM API endpoint
            session: Optional requests session for connection pooling
        """
        self.model = model
        self.provider = provider
        self.ollama_url = ollama_url
        self.vllm_url = vllm_url
        self._session = session or requests.Session()

    def prompt(self, question: str, retrieved: Any) -> tuple[str, float]:
        """Generate an answer given a question and retrieved documents.

        Args:
            question: The question to answer
            retrieved: Retrieved documents (can be str, dict, or list)

        Returns:
            Tuple of (generated_answer, first_token_latency)
        """
        prompt = self.build_prompt(question, retrieved)
        return self._query(prompt)

    def build_prompt(self, question: str, retrieved: Any) -> str:
        """Build a prompt from question and retrieved documents.

        The prompt instructs the LLM to extract exact phrases from documents
        rather than generating from memory.
        """
        docs_section = self._format_retrieved(retrieved)
        return (
            "You are given a question and a set of documents. "
            "Your task is to answer using as few words as possible, selecting only the exact words or phrases from the relevant documents that directly answer the question. "
            "Do not include any introductory phrases, summaries, explanations, citations, or meta language (e.g., 'the document states'). "
            "Do not paraphrase. Do not use punctuation. Do not add anything not found in the documents. "
            "Your output must contain only the exact words copied from all relevant documents — nothing else.\n\n"
            f"{docs_section}\n\nQuestion: {question}\n\nAnswer:"
        )

    def _format_retrieved(self, retrieved: Any) -> str:
        """Format retrieved documents into a prompt section."""
        if isinstance(retrieved, str):
            return retrieved.strip()
        if not retrieved:
            return ""
        if isinstance(retrieved, dict):
            retrieved_iterable = [retrieved]
        else:
            retrieved_iterable = retrieved

        formatted_docs: list[str] = []
        for idx, entry in enumerate(retrieved_iterable, start=1):
            if isinstance(entry, str):
                formatted_docs.append(f"Document ({idx}): {entry}")
                continue
            title = entry.get("title") or f"doc-{idx}"
            body = entry.get("doc") or entry.get("text") or ""
            formatted_docs.append(f"Document ({idx}) (title: {title}): {body}")
        return "\n\n".join(formatted_docs)

    def _query(self, prompt: str) -> tuple[str, float]:
        """Send a prompt to the LLM server and return the response with latency."""
        start = time.time()
        if self.provider == "ollama":
            request_url = self.ollama_url
            payload = {"model": self.model, "prompt": prompt, "stream": True}
        else:
            request_url = self.vllm_url
            payload = {"model": self.model, "prompt": prompt, "stream": True}

        try:
            response = self._session.post(request_url, json=payload, stream=True)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            return f"[ERROR] {exc}", 0.0

        first_token = None
        content = ""

        if self.provider == "ollama":
            for line in response.iter_lines():
                if not line:
                    continue
                if first_token is None:
                    first_token = time.time() - start
                data = json.loads(line.decode("utf-8"))
                content += data.get("response", "")
        else:
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = line.decode("utf-8").strip()
                if chunk.startswith("data:"):
                    chunk = chunk[5:].strip()
                if not chunk or chunk == "[DONE]":
                    continue
                if first_token is None:
                    first_token = time.time() - start
                data = json.loads(chunk)
                choices = data.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                piece = choice.get("text")
                if not piece:
                    piece = (choice.get("delta") or {}).get("content", "")
                content += piece

        return content.strip(), first_token or 0.0


def query_batch(
    llm: LLM,
    questions: Sequence[str],
    retrieved_docs: Sequence[Any],
) -> list[tuple[str, float]]:
    """Query the LLM with multiple questions concurrently using threads.

    Args:
        llm: LLM client instance
        questions: List of questions
        retrieved_docs: List of retrieved documents (same length as questions)

    Returns:
        List of (answer, first_token_latency) tuples
    """
    if len(questions) != len(retrieved_docs):
        raise ValueError("questions and retrieved_docs must be the same length")
    if not questions:
        return []

    results: list[tuple[str, float]] = [("", 0.0)] * len(questions)
    workers = len(questions)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(llm.prompt, q, retrieved_docs[idx]): idx
            for idx, q in enumerate(questions)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            results[idx] = future.result()
    return results


def bulk_eval(
    llm: LLM,
    questions: Sequence[str],
    retrieved_docs: Sequence[Any],
    references: Sequence[str] | None = None,
    batch_size: int = 1,
    output_path: str | Path = "evaluation_results.csv",
) -> pd.DataFrame:
    """Evaluate LLM responses with ROUGE scoring.

    Args:
        llm: LLM client instance
        questions: List of questions
        retrieved_docs: List of retrieved documents (same length as questions)
        references: Optional list of ground truth answers for ROUGE scoring
        batch_size: Number of questions to process per batch
        output_path: Path to save results CSV

    Returns:
        DataFrame with evaluation results
    """
    if len(questions) != len(retrieved_docs):
        raise ValueError("questions and retrieved_docs must be the same length")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    references = references or []
    rouge_metric = evaluate.load("rouge")
    final_records: list[dict[str, Any]] = []

    for start in range(0, len(questions), batch_size):
        end = start + batch_size
        batch_questions = questions[start:end]
        batch_docs = retrieved_docs[start:end]
        answers = query_batch(llm, batch_questions, batch_docs)

        for offset, (prediction, latency) in enumerate(answers):
            idx = start + offset
            gold = references[idx] if idx < len(references) else ""
            rouge_scores = rouge_metric.compute(
                predictions=[prediction],
                references=[gold],
                use_aggregator=True,
            )
            final_records.append(
                {
                    "question": batch_questions[offset],
                    "prediction": prediction,
                    "reference": gold,
                    "rouge-1": rouge_scores["rouge1"],
                    "rouge-L": rouge_scores["rougeL"],
                    "latency_first_token": latency,
                }
            )

    df = pd.DataFrame(final_records)
    df.to_csv(output_path, index=False)
    return df


def _read_json(path: str | Path) -> Any:
    """Read and parse a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line interface for LLM evaluation.

    Usage:
        python llm_eval.py rag_results=prompts.json groundtruth=answers.json \\
            model=llama3 provider=ollama batch_size=4 output=results.csv
    """
    args = dict(arg.split("=", 1) for arg in (argv or sys.argv[1:]))

    # Load RAG results
    rag_path = args.get("rag_results") or "prompts.json"
    rag_records = _read_json(rag_path)
    questions = [item["question"] for item in rag_records]
    retrieved_docs = [item.get("docs", []) for item in rag_records]

    # Load ground truth if provided
    references = _read_json(args["groundtruth"]) if "groundtruth" in args else None

    # Initialize LLM client
    llm = LLM(
        model=args.get("model", "llama3"),
        provider=args.get("provider", "ollama")
    )

    # Run evaluation
    output_path = args.get("output", "evaluation_results.csv")
    bulk_eval(
        llm,
        questions,
        retrieved_docs,
        references=references,
        batch_size=int(args.get("batch_size", 1)),
        output_path=output_path,
    )
    print(f"✅ Saved results to {output_path}")


if __name__ == "__main__":
    main()

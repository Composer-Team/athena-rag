#!/usr/bin/env python3
"""End-to-end RAG benchmark pipeline.

Loads ``config.yaml``, then orchestrates:
    embed queries -> Milvus search -> LLM inference -> evaluate (ROUGE)

Usage::

    python run_pipeline.py                    # uses ./config.yaml
    python run_pipeline.py --config my.yaml   # custom config path
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from emb.emb_query import fetch_embeddings
from llm.llm_eval import LLM, bulk_eval
from metrics import MetricsCollector
from milvus.milvus_tasks_backup import MilvusInterface


def _load_config(path: str | Path) -> dict[str, Any]:
    """Read and return the YAML config file."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_json(path: str | Path) -> Any:
    """Read and return a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the RAG benchmark pipeline.")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML config file (default: config.yaml)",
    )
    args = parser.parse_args(argv)

    # ---- Load config & declare all settings up front ----
    cfg = _load_config(args.config)

    embedding_model: str = cfg["embedding_model"]
    emb_api_url: str = cfg.get("emb_api_url", "http://localhost:8000/v1/embeddings")

    milvus_uri: str = cfg.get("milvus_uri", "http://localhost:19530")
    milvus_token: str = cfg.get("milvus_token", "root:Milvus")
    collection_name: str = cfg["collection_name"]
    vector_field: str = cfg.get("vector_field", "embedding")
    search_limit: int = cfg.get("search_limit", 5)
    search_params: dict[str, Any] = cfg.get("search_params", {"metric_type": "COSINE"})
    output_fields: list[str] = cfg.get("output_fields", ["id", "text"])

    llm_model: str = cfg.get("llm_model", "llama3")
    llm_provider: str = cfg.get("llm_provider", "ollama")
    batch_size: int = cfg.get("batch_size", 4)

    input_file: str = cfg.get("input_file", "prompts.json")
    groundtruth_file: str | None = cfg.get("groundtruth_file")
    output_file: str = cfg.get("output_file", "results.csv")

    collect_metrics: bool = cfg.get("collect_metrics", False)
    metrics_output: str = cfg.get("metrics_output", "metrics.json")

    # ---- Initialize shared objects ----
    metrics = MetricsCollector(enabled=collect_metrics)
    db = MilvusInterface(uri=milvus_uri, token=milvus_token)
    llm = LLM(model=llm_model, provider=llm_provider)

    # ---- Load input data ----
    records = _load_json(input_file)
    questions = [r["question"] for r in records]
    print(f"Loaded {len(questions)} questions from {input_file}")

    references: list[str] | None = None
    if groundtruth_file and Path(groundtruth_file).exists():
        references = _load_json(groundtruth_file)
        print(f"Loaded {len(references)} references from {groundtruth_file}")

    # ---- Embed queries ----
    with metrics.timed("embed_latency"):
        embeddings = fetch_embeddings(
            questions, model=embedding_model, api_url=emb_api_url,
        )
    print(f"Embeddings shape: {embeddings.shape}")

    # ---- Milvus search ----
    with metrics.timed("search_latency"):
        search_results = db.search(
            collection_name=collection_name,
            anns_field_name=vector_field,
            emb_in=embeddings.tolist(),
            limit=search_limit,
            search_params=search_params,
            output_fields=output_fields,
        )

    retrieved_docs: list[list[dict[str, Any]]] = []
    for hits in search_results:
        docs = []
        for hit in hits:
            entity = hit.get("entity", {})
            docs.append({"text": entity.get("text", ""), "id": entity.get("id", "")})
        retrieved_docs.append(docs)
    print(f"Retrieved docs for {len(retrieved_docs)} queries")

    # ---- LLM evaluation ----
    with metrics.timed("llm_batch_latency"):
        df = bulk_eval(
            llm,
            questions,
            retrieved_docs,
            references=references,
            batch_size=batch_size,
            output_path=output_file,
        )
    print(f"Saved evaluation results to {output_file}")

    # ---- Collect final metrics ----
    if metrics.enabled and "rouge-1" in df.columns:
        metrics.records.append(("avg_rouge1", float(df["rouge-1"].mean())))
        metrics.records.append(("avg_rougeL", float(df["rouge-L"].mean())))

    if metrics.enabled:
        stage_keys = {"embed_latency", "search_latency", "llm_batch_latency"}
        e2e = sum(s for lbl, s in metrics.records if lbl in stage_keys)
        metrics.records.append(("end_to_end_latency", e2e))

    # ---- Save metrics & print summary ----
    metrics.save(metrics_output)

    summary = metrics.summary()
    if summary:
        print(f"\nSaved metrics to {metrics_output}")
        print("-" * 40)
        for label, value in summary.items():
            if "latency" in label:
                print(f"  {label:30s}  {value:.4f} s")
            else:
                print(f"  {label:30s}  {value:.4f}")
        print("-" * 40)

    print("Done.")


if __name__ == "__main__":
    main()

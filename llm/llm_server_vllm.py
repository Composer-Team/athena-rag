"""Utility script to launch a VLLM text-generation server."""

import subprocess
import yaml
import sys
import os


def load_model_name(config_path: str = "config.yaml") -> str:
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_name = cfg.get("llm_model")
    if not model_name:
        print("'llm_model' not found in config.yaml")
        sys.exit(1)
    return model_name


def main() -> None:
    model_name = load_model_name()
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_name,
        "--host",
        "0.0.0.0",
        "--port",
        "8001",
    ]
    print("Launching LLM server:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

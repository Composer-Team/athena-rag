
"""
Contains util functions to host and query an embedding model hosted by VLLM. 
"""
import subprocess
import yaml
import sys
import os

def load_model_name(config_path="config.yaml"):
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_name = cfg.get("embedding_model")
    if not model_name:
        print("'embedding_model' not found in config.yaml")
        sys.exit(1)
    return model_name

def main():
    model_name = load_model_name()
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_name,
        "--task", "embed",
        "--host", "0.0.0.0",
        "--port", "8000"
    ]
    print("Launching embedding server:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()

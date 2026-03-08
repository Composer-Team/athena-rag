"""Utility script to launch an Ollama server."""

import subprocess
import sys


def main() -> None:
    """Start the Ollama server.
    """
    cmd = ["ollama", "serve"]
    print("Launching Ollama server:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

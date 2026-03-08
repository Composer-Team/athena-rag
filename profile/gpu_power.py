import os, time, random, subprocess, signal
import torch
from vllm import LLM
#infly/INF-retriever-v1-1.5b
#BAAI/bge-small-en-v1.5
MODEL = os.environ.get("MODEL", "infly/INF-retriever-v1-1.5b")
DURATION_SEC = int(os.environ.get("DURATION_SEC", "5"))
SAMPLE_MS = int(os.environ.get("SAMPLE_MS", "250"))
LOG = os.environ.get("LOG", f"power_{int(time.time())}.csv")
BATCH = int(os.environ.get("BATCH", "8"))

PROMPTS = [
    "Explain locality-sensitive hashing briefly.",
    "List five uses of vector databases.",
    "Define SIMD in one sentence.",
    "Dense retrieval vs BM25.",
    "Pros and cons of HNSW.",
    "GPU memory bandwidth bottlenecks.",
    "BGE-small-en-v1.5 is a compact embedding model.",
    "INF retriever targets retrieval quality.",
]

print(f"[vLLM] Loading {MODEL} for embeddings...")
llm = LLM(model=MODEL, task="embed", enforce_eager=True)

time.sleep(5)  # short pause like your server startup sleep

print(f"[nvidia-smi] Logging power to: {LOG}")
nsmi = [
    "nvidia-smi",
    "--query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
    "--format=csv", f"--loop-ms={SAMPLE_MS}"
]
nsmi_proc = subprocess.Popen(nsmi, stdout=open(LOG, "w"), stderr=subprocess.DEVNULL)

print(f"[run] Driving embeddings for ~{DURATION_SEC}s ...")
end = time.time() + DURATION_SEC
total = 0
while time.time() < end:
    batch = [random.choice(PROMPTS) for _ in range(BATCH)]
    outputs = llm.embed(batch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total += len(outputs)

nsmi_proc.terminate()
print(f"[done] Power log saved to {LOG}")
print(f"[done] Sent {total} texts in ~{DURATION_SEC}s")

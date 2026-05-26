from openai import OpenAI
from semanticache import wrap, CacheConfig

config = CacheConfig(
    backend="memory",
    l2_enabled=True,
    l2_threshold=0.65,
    l2_embedder="local",
    l2_embedder_model="all-mpnet-base-v2",
)
client = wrap(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    config=config,
)

MODEL = "llama3.1:latest"


def ask(question, label):
    import time
    print(f"\n=== {label} ===")
    print(f"Q: {question}")
    t0 = time.time()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
    )
    elapsed = time.time() - t0
    # FIX: cache hits now return a proper ChatCompletion — no more branching needed
    print(f"A: {resp.choices[0].message.content[:120]}...")
    print(f"Time: {elapsed:.3f}s")


print(">>> L1: exact match")
ask("What is retrieval augmented generation?", "Call 1: miss (first time)")
ask("What is retrieval augmented generation?", "Call 2: L1 hit (0.000s expected)")

print("\n>>> L2: semantic similarity (full terms)")
ask("Explain how retrieval augmented generation works", "Call 3: L2 hit (score ~0.92)")
ask("How does retrieval augmented generation improve LLM responses?", "Call 4: L2 hit (score ~0.67)")

print("\n>>> L2: acronym expansion")
ask("What is RAG in AI?",     "Call 5: L2 hit (RAG expanded)")
ask("How do LLMs use RAG?",   "Call 6: L2 hit (LLMs + RAG expanded)")

print("\n>>> Should NOT hit (unrelated)")
ask("What is the boiling point of water?", "Call 7: miss expected")

print("\n>>> stream=True passes through without caching (no crash)")
import time
t0 = time.time()
stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Say hi in one word"}],
    stream=True,
)
chunks = list(stream)
print(f"Streaming: got {len(chunks)} chunks in {time.time()-t0:.2f}s — no crash ✓")

print("\n=== Tracker Summary ===")
s = client.tracker.summary()
print(f"Total requests : {s.total_requests}")
print(f"L1 hits        : {s.l1_hits}")
print(f"L2 hits        : {s.l2_hits}")
print(f"Misses         : {s.misses}")
print(f"Hit rate       : {s.hit_rate*100:.1f}%")
print(f"Tokens saved   : {s.tokens_saved}")
print(f"Cost saved     : ${s.cost_saved_usd:.4f}  (local model = $0.00 is correct)")

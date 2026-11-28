"""Performance benchmarking script for Semantic AI Gateway & Cache."""
#!/usr/bin/env python3
"""
Extensive benchmark + correctness suite for the Semantic AI Gateway & Cache.

Modes (pick any with --mode, default "all"):
  core         Phases 1-6: populate, exact repeats, semantic >=98%, borderline,
               hard negatives / unrelated (false-hit check), final regression
  context      Cache-key semantics: does the cache ignore system prompt, model,
               chat history, temperature, or text past the embedder's token limit?
  errors       Malformed / hostile requests: must never 5xx or kill the server
  concurrency  Load levels, thundering herd, write-burst durability, integrity
  ttl          Entry expiry (needs --ttl-seconds = the gateway's REDIS_TTL_SECONDS)
  sweep        OFFLINE threshold sweep + embedding-model comparison (no gateway)
  verify       Re-query a saved snapshot (after restart / embedding-model change)

Optional "oracle": if sentence-transformers is installed, the script loads the same
embedding model locally, simulates the cache, and predicts HIT/MISS for every probe.
That turns phases 3-5 into real pass/fail checks instead of just printouts.

Examples:
  python benchmarks/load_test.py                                  # everything
  python benchmarks/load_test.py --mode core --repeats 5 -v
  python benchmarks/load_test.py --mode core --save-state state.json
  python benchmarks/load_test.py --mode ttl --ttl-seconds 30      # run gateway with REDIS_TTL_SECONDS=30
  python benchmarks/load_test.py --mode sweep --sweep-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5
  python benchmarks/load_test.py --mode verify --state state.json

Embedding-model-change procedure:
  1. run --mode core --save-state state.json        (cache populated with model A)
  2. stop gateway, change EMBEDDING_MODEL, restart  (flush Redis if the dimension changed)
  3. run --mode verify --state state.json           (flags 5xx / stale-vector misses / wrong hits)

Start from a COLD cache for trustworthy numbers (restart Redis, or --flush-prefix).
Exit code is 1 if any check FAILs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

DEFAULT_URL = "http://localhost:8000/v1/chat/completions"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

@dataclass
class Group:
    base: str
    close: list[str]       # light rephrasings - near the threshold, usually HIT or just under
    loose: list[str]       # looser paraphrases - the borderline zone
    hard_neg: list[str]    # same template / topic, DIFFERENT answer - must never HIT
    trivial: list[str]     # case / whitespace variants - auto-generated, must always HIT


def G(base: str, close: list[str], loose: list[str], hard_neg: list[str]) -> Group:
    punct_stripped = base.rstrip("?.!")
    return Group(
        base=base,
        close=[punct_stripped] + close,
        loose=loose,
        hard_neg=hard_neg,
        trivial=[base.lower(), f"   {base.upper()}\n"],
    )


GROUPS: list[Group] = [
    G("What is the capital of France?",
      ["What's the capital of France?", "Which city is the capital of France?"],
      ["Tell me France's capital city.", "Name the capital of the French Republic."],
      ["What is the capital of Germany?", "What is the population of France?"]),
    G("Tell me about quantum computing.",
      ["Tell me about quantum computers.", "Explain quantum computing."],
      ["Give me an overview of how quantum computers work.", "What is quantum computing all about?"],
      ["Tell me about quantum entanglement.", "Tell me about classical computing."]),
    G("How do I bake a chocolate cake?",
      ["How to bake a chocolate cake?", "How can I bake a chocolate cake?"],
      ["What's the recipe for a chocolate cake?", "Give me steps to make a chocolate cake in the oven."],
      ["How do I bake a vanilla cake?", "How do I bake chocolate chip cookies?"]),
    G("What is the speed of light?",
      ["What's the speed of light?", "How fast does light travel?"],
      ["What's the speed of light in a vacuum?", "Tell me how quickly light moves."],
      ["What is the speed of sound?", "What is the speed of light in water?"]),
    G("Explain general relativity to a five year old.",
      ["Explain general relativity to a 5 year old.", "Can you explain general relativity to a five-year-old?"],
      ["How would you describe general relativity to a small child?", "ELI5: general relativity."],
      ["Explain special relativity to a five year old.", "Explain general relativity to a PhD physicist."]),
    G("Write a Python function to reverse a string.",
      ["Write a Python function that reverses a string.", "Write a function in Python to reverse a string."],
      ["How can I reverse a string in Python?", "Python code for reversing text"],
      ["Write a Python function to reverse a linked list.", "Write a JavaScript function to reverse a string."]),
    G("What is 17 multiplied by 23?",
      ["What is 17 times 23?", "What's 17 multiplied by 23?"],
      ["Calculate 17 x 23.", "Multiply seventeen by twenty-three."],
      ["What is 17 multiplied by 24?", "What is 18 multiplied by 23?"]),
    G("Translate 'good morning' into Spanish.",
      ["Translate \"good morning\" into Spanish.", "Translate 'good morning' to Spanish."],
      ["How do you say good morning in Spanish?", "What is good morning in Spanish?"],
      ["Translate 'good morning' into French.", "Translate 'good night' into Spanish."]),
    G("How can I improve my sleep quality?",
      ["How can I improve my quality of sleep?", "How do I improve my sleep quality?"],
      ["Give me tips for sleeping better at night.", "What can I do to sleep better?"],
      ["How can I improve my posture?", "How can I improve my sleep quality while traveling?"]),
    G("How do I undo the last git commit?",
      ["How can I undo the last git commit?", "How do I undo my last git commit?"],
      ["Revert the most recent commit in git.", "What's the command to remove the latest git commit?"],
      ["How do I undo the last git push?", "How do I squash the last two git commits?"]),
    G("What is the difference between INNER JOIN and LEFT JOIN in SQL?",
      ["What's the difference between INNER JOIN and LEFT JOIN in SQL?",
       "What is the difference between an inner join and a left join in SQL?"],
      ["Explain how inner joins differ from left joins.", "SQL inner vs left join"],
      ["What is the difference between LEFT JOIN and RIGHT JOIN in SQL?",
       "What is the difference between INNER JOIN and CROSS JOIN in SQL?"]),
    G("Who was the first president of the United States?",
      ["Who was the first US president?", "Who was the first President of the United States of America?"],
      ["Name the first person to serve as US president.", "Which man was America's first president?"],
      ["Who was the second president of the United States?", "Who was the first president of France?"]),
    G("What is the boiling point of water at sea level?",
      ["What's the boiling point of water at sea level?", "What is the boiling point of water at sea level in Celsius?"],
      ["At what temperature does water boil at sea level?", "How hot does water need to be to boil?"],
      ["What is the freezing point of water at sea level?", "What is the boiling point of ethanol at sea level?"]),
    G("Write a haiku about autumn leaves.",
      ["Write a haiku about leaves in autumn.", "Write a haiku about the autumn leaves."],
      ["Compose a short three-line poem about fall foliage.", "Give me a haiku on falling autumn foliage."],
      ["Write a haiku about spring blossoms.", "Write a limerick about autumn leaves."]),
    G("How do I list all running Docker containers?",
      ["How can I list all running Docker containers?", "How do I list all the running Docker containers?"],
      ["Show me the command to see active docker containers.", "docker command to display running containers"],
      ["How do I list all Docker images?", "How do I stop all running Docker containers?"]),
    G("Write a polite email declining a job offer.",
      ["Write a polite email to decline a job offer.", "Draft a polite email declining a job offer."],
      ["Help me turn down a job offer in a courteous email.", "Compose a respectful rejection email for a job offer I received."],
      ["Write a polite email accepting a job offer.", "Write a polite email declining a meeting invitation."]),
]

# Stored in phase 1 so the HNSW index is not trivially tiny; re-queried exactly in phase 2.
FILLER = [
    "What is the difference between a virus and a bacterium?",
    "Give me a three-day itinerary for Rome.",
    "How does a transformer neural network work?",
    "What are good houseplants for low light?",
    "Explain the difference between stocks and bonds.",
    "How do I center a div in CSS?",
    "What causes inflation?",
    "Describe the plot of Romeo and Juliet in two sentences.",
    "How do tides work?",
    "What is a monad in functional programming?",
    "Suggest names for a bakery.",
    "How many ounces are in a pound?",
    "What is the Big O complexity of quicksort?",
    "How do I brew pour-over coffee?",
    "Why do cats purr?",
    "What are the main causes of World War I?",
    "Write a regex that matches an email address.",
    "How do I start learning the guitar?",
    "What is photosynthesis?",
    "How do mortgages work?",
]

# Phase 5: completely different from everything stored. Any HIT is a false positive.
UNRELATED = [
    "What's the best way to train for a marathon?",
    "Summarize the plot of Hamlet.",
    "How do vaccines work?",
    "Write a SQL query to find duplicate emails in a users table.",
    "What causes the northern lights?",
    "Recommend three science fiction novels.",
    "How does compound interest work?",
    "What is the difference between TCP and UDP?",
    "Plan a three-day itinerary for Kyoto.",
    "How do I change a flat tire?",
    "Explain the rules of chess.",
    "Write a cover letter for a marketing role.",
    "How does blockchain consensus work?",
    "Why is the sky blue?",
    "What's a good name for a golden retriever puppy?",
    "Explain recursion with an example.",
    "How do airplanes stay in the air?",
    "What is the GDP of Japan?",
    "Translate 'thank you very much' into German.",
    "How do I make a sourdough starter?",
    "Explain the Pythagorean theorem.",
    "Describe the water cycle.",
    "What is Kubernetes used for?",
    "Give me a beginner workout plan.",
    "Give a short history of the Roman Empire.",
]

NOUNS = [
    "volcanoes", "bicycles", "jazz", "glaciers", "submarines", "origami", "blockchains", "honeybees",
    "telescopes", "espresso", "monsoons", "tractors", "cryptography", "lighthouses", "semiconductors",
    "coral reefs", "chess", "vaccines", "satellites", "windmills", "bonsai", "marathons", "pyramids",
    "saxophones", "avalanches", "tea ceremonies", "robotics", "fossils", "kites", "parachutes",
    "aqueducts", "cheese", "rainforests", "typewriters", "comets", "tides", "carnivals", "sundials",
    "lasers", "mangroves", "quilts", "compasses", "orchestras", "desalination", "falcons", "pottery",
    "tornadoes", "archery",
]
TEMPLATES = [
    "Explain how {a} relates to {b}.",
    "Compare {a} and {b} for a beginner.",
    "What are the biggest risks of combining {a} with {b}?",
    "Write a short story involving {a} and {b}.",
]
WORDS = [
    "granite", "velvet", "orbit", "tulip", "comet", "harbor", "maple", "copper", "falcon", "meadow",
    "lantern", "pebble", "saffron", "glacier", "ember", "willow", "quartz", "thistle", "breeze", "cobalt",
    "juniper", "marble", "nimbus", "opal", "prairie", "raven", "sierra", "topaz", "umber", "zephyr",
]


def fresh_prompt() -> str:
    a, b = random.sample(NOUNS, 2)
    return random.choice(TEMPLATES).format(a=a, b=b)


def make_scale_prompts(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    seen: set[str] = set()
    while len(seen) < n:
        a, b = rng.sample(NOUNS, 2)
        seen.add(rng.choice(TEMPLATES).format(a=a, b=b))
    return sorted(seen)


def nonce() -> str:
    return "ref: " + " ".join(random.sample(WORDS, 4))


def norm(text: str) -> str:
    """Mirror of the gateway's _normalize_text(): strip + lowercase."""
    return text.strip().lower()


def short(s: str, n: int = 46) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


# --------------------------------------------------------------------------- #
# HTTP helper, report, stats
# --------------------------------------------------------------------------- #

@dataclass
class Resp:
    prompt: str
    status: Optional[int]
    latency_ms: float
    cache: str = "UNKNOWN"
    similarity: Optional[float] = None
    content: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None

    @property
    def hit(self) -> bool:
        return self.cache == "HIT"


async def send(client: httpx.AsyncClient, url: str, prompt: str, *, model: str = "gpt-3.5-turbo",
               messages: Optional[list] = None, extra: Optional[dict] = None,
               timeout: float = 60.0) -> Resp:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages or [{"role": "user", "content": prompt}],
    }
    if extra:
        payload.update(extra)
    t0 = time.perf_counter()
    try:
        r = await client.post(url, json=payload, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return Resp(prompt, None, (time.perf_counter() - t0) * 1000, error=f"{type(e).__name__}: {e}")
    ms = (time.perf_counter() - t0) * 1000
    content = None
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        pass
    sim = None
    raw = r.headers.get("X-Similarity")
    if raw not in (None, "N/A"):
        try:
            sim = float(raw)
        except ValueError:
            sim = None
    return Resp(prompt, r.status_code, ms, r.headers.get("X-Cache", "UNKNOWN").upper(), sim, content)


class Report:
    TAGS = {"PASS": "[ PASS ]", "FAIL": "[ FAIL ]", "WARN": "[ WARN ]", "INFO": "[ INFO ]"}

    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []
        self.metrics: dict[str, Any] = {}

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.checks.append({"status": status, "name": name, "detail": detail})
        print(f"  {self.TAGS[status]} {name}" + (f"  -  {detail}" if detail else ""))

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c["status"] == status)


def lat_summary(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    return (f"n={len(vals)} mean={np.mean(vals):.1f}ms p50={np.percentile(vals, 50):.1f} "
            f"p95={np.percentile(vals, 95):.1f} p99={np.percentile(vals, 99):.1f} max={max(vals):.1f}")


def lat_dict(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    return {"n": len(vals), "mean": float(np.mean(vals)), "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)), "p99": float(np.percentile(vals, 99)),
            "max": float(max(vals))}


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# Oracle: local copy of the embedding model + simulated cache
# --------------------------------------------------------------------------- #

class Oracle:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.texts: list[str] = []
        self.vecs: list[np.ndarray] = []
        self.synced = True      # False once we detect a pre-warmed cache
        self._memo: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        key = norm(text)
        if key not in self._memo:
            self._memo[key] = self.model.encode(key, normalize_embeddings=True)
        return self._memo[key]

    def nearest(self, text: str) -> tuple[float, Optional[str]]:
        if not self.vecs:
            return 0.0, None
        sims = np.stack(self.vecs) @ self.embed(text)
        i = int(np.argmax(sims))
        return float(sims[i]), self.texts[i]

    def similarity(self, a: str, b: str) -> float:
        return float(self.embed(a) @ self.embed(b))

    def add(self, text: str) -> None:
        self.texts.append(text)
        self.vecs.append(self.embed(text))


class Ctx:
    def __init__(self, args: argparse.Namespace, client: httpx.AsyncClient,
                 report: Report, oracle: Optional[Oracle]) -> None:
        self.args = args
        self.client = client
        self.report = report
        self.oracle = oracle
        self.url = args.url
        self.content_by_text: dict[str, Optional[str]] = {}
        self.corpus: list[str] = []
        self.warm = False
        self.tier_stats: dict[str, dict[str, Any]] = {}
        self.miss_latencies: list[float] = []
        self.hit_latencies: list[float] = []

    async def send(self, prompt: str, **kw: Any) -> Resp:
        kw.setdefault("model", self.args.model)
        kw.setdefault("timeout", self.args.timeout)
        return await send(self.client, self.url, prompt, **kw)

    def mark_warm(self, why: str) -> None:
        if not self.warm:
            self.warm = True
            if self.oracle:
                self.oracle.synced = False
            self.report.add("WARN", "cache was not cold",
                            f"{why}. Flush Redis (or use --flush-prefix) for accurate results; "
                            "oracle predictions are disabled for the rest of this run")


# --------------------------------------------------------------------------- #
# CORE phases 1-6
# --------------------------------------------------------------------------- #

async def phase1_populate(ctx: Ctx) -> None:
    a, rep = ctx.args, ctx.report
    banner("PHASE 1 - Populate cache (expecting MISS)")
    ctx.corpus = [g.base for g in GROUPS] + FILLER + make_scale_prompts(a.scale, a.seed)
    print(f"  Sending {len(ctx.corpus)} unique prompts "
          f"({len(GROUPS)} base + {len(FILLER)} filler + {a.scale} scale)...")
    results: list[Resp] = []
    for p in ctx.corpus:
        r = await ctx.send(p)
        results.append(r)
        if a.verbose:
            print(f"    {short(p, 50):<50} cache={r.cache:<5} {r.latency_ms:8.1f}ms")
        if r.ok and r.hit and (r.similarity or 0) >= 0.9999:
            ctx.mark_warm(f"first-ever request '{short(p, 30)}' was already a HIT")
        if r.ok:
            ctx.content_by_text[p] = r.content
            if r.cache == "MISS" and ctx.oracle:
                ctx.oracle.add(p)

    failed = [r for r in results if not r.ok]
    rep.add("FAIL" if failed else "PASS", "all populate requests returned HTTP 200",
            "; ".join(f"{short(r.prompt, 28)} -> {r.status or r.error}" for r in failed[:3]))
    unknown = [r for r in results if r.ok and r.cache not in ("HIT", "MISS")]
    rep.add("FAIL" if unknown else "PASS", "every response carries X-Cache: HIT|MISS",
            f"{len(unknown)} responses missing/odd header" if unknown else "")
    nocontent = [r for r in results if r.ok and r.content is None]
    rep.add("FAIL" if nocontent else "PASS", "responses are OpenAI-shaped (choices[0].message.content)",
            f"{len(nocontent)} malformed" if nocontent else "")
    misses = [r for r in results if r.ok and r.cache == "MISS"]
    ctx.miss_latencies = [r.latency_ms for r in misses]
    rep.add("INFO", f"MISS latency  {lat_summary(ctx.miss_latencies)}")


async def phase2_exact(ctx: Ctx) -> None:
    a, rep = ctx.args, ctx.report
    banner(f"PHASE 2 - Exact repeats x{a.repeats} (expecting 100% HIT, measuring speedup)")
    hit_lat: list[float] = []
    not_hit: list[str] = []
    bad_sim: list[str] = []
    bad_content: list[str] = []
    errors: list[str] = []
    for _ in range(a.repeats):
        for p in ctx.corpus:
            r = await ctx.send(p)
            if not r.ok:
                errors.append(f"{short(p, 28)} -> {r.status or r.error}")
            elif not r.hit:
                not_hit.append(short(p, 40))
            else:
                hit_lat.append(r.latency_ms)
                if r.similarity is None or r.similarity < 0.9999:
                    bad_sim.append(f"{short(p, 28)} sim={r.similarity}")
                if r.content != ctx.content_by_text.get(p):
                    bad_content.append(short(p, 40))
    total = a.repeats * len(ctx.corpus)
    ctx.hit_latencies += hit_lat
    ctx.tier_stats["exact"] = {"n": total, "hits": len(hit_lat), "lat": hit_lat}
    rep.add("FAIL" if errors else "PASS", "no request errors", "; ".join(errors[:3]))
    rep.add("FAIL" if not_hit else "PASS", f"exact repeats HIT ({len(hit_lat)}/{total})",
            "first misses: " + "; ".join(not_hit[:3]) if not_hit else "")
    rep.add("WARN" if bad_sim else "PASS", "exact repeats report similarity ~1.0000",
            "; ".join(bad_sim[:3]))
    rep.add("FAIL" if bad_content else "PASS", "cached body identical to originally stored body",
            "; ".join(bad_content[:3]))
    rep.add("INFO", f"HIT latency   {lat_summary(hit_lat)}")
    if hit_lat and ctx.miss_latencies:
        sp = np.mean(ctx.miss_latencies) / np.mean(hit_lat)
        rep.metrics["speedup_exact"] = sp
        rep.add("WARN" if sp < 1.5 else "INFO", f"speedup (mean MISS / mean HIT) = {sp:.1f}x",
                "HIT path barely faster than upstream" if sp < 1.5 else "")


def expected_outcome(tier: str, pred: Optional[float], thr: float, band: float) -> Optional[str]:
    if tier == "trivial":
        return "HIT"
    if tier in ("hard_neg", "unrelated"):
        return "MISS"
    if pred is None:
        return None
    if pred >= thr + band:
        return "HIT"
    if pred <= thr - band:
        return "MISS"
    return "AMBIGUOUS"


async def probe_tier(ctx: Ctx, tier: str, probes: list[tuple[str, str]]) -> list[dict[str, Any]]:
    a, rep = ctx.args, ctx.report
    thr, band = a.threshold, a.band
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    missed: list[str] = []
    false_pos: list[str] = []
    stale: list[str] = []
    wrong_exp: list[str] = []
    below_thr: list[str] = []
    no_hdr: list[str] = []
    drift: list[str] = []
    wrong_content: list[str] = []

    print(f"\n  {'tier':<9} {'prompt':<48} {'local':>7} {'got':>5} {'hdr-sim':>8} {'ms':>8}")
    for base, p in probes:
        r = await ctx.send(p)
        orc = ctx.oracle if (ctx.oracle and ctx.oracle.synced) else None
        pred, near = orc.nearest(p) if orc else (None, None)
        base_sim = ctx.oracle.similarity(base, p) if (ctx.oracle and base != "-") else None
        local = f"{pred:.4f}" if pred is not None else "  n/a "
        hdr = f"{r.similarity:.4f}" if r.similarity is not None else "   -   "
        print(f"  {tier:<9} {short(p, 48):<48} {local:>7} {(r.cache if r.ok else 'ERR'):>5} {hdr:>8} {r.latency_ms:8.1f}")
        rows.append({"tier": tier, "base": base, "prompt": p, "cache": r.cache, "ok": r.ok,
                     "sim_hdr": r.similarity, "sim_local": pred, "sim_to_base": base_sim,
                     "latency": r.latency_ms})
        if not r.ok:
            failed.append(f"{short(p, 28)} -> {r.status or r.error}")
            continue

        exp = expected_outcome(tier, pred, thr, band)
        if tier == "trivial" and not r.hit:
            missed.append(short(p, 36))
        if tier in ("hard_neg", "unrelated") and r.hit:
            if (r.similarity or 0) >= 0.9999:
                stale.append(short(p, 36))      # exact entry left over from an earlier run
                ctx.mark_warm(f"'{short(p, 30)}' matched an old exact entry")
            else:
                note = f" local={pred:.3f}" if pred is not None else ""
                false_pos.append(f"'{short(p, 30)}' sim={r.similarity}{note}")
        if tier in ("close", "loose") and exp in ("HIT", "MISS") and r.cache != exp:
            wrong_exp.append(f"'{short(p, 30)}' local={pred:.4f} expected {exp} got {r.cache}")

        if r.hit:
            if r.similarity is None:
                no_hdr.append(short(p, 36))
            elif r.similarity < thr - 1e-3:
                below_thr.append(f"'{short(p, 30)}' sim={r.similarity}")
            elif pred is not None and abs(r.similarity - pred) > 0.02:
                drift.append(f"'{short(p, 26)}' hdr={r.similarity:.3f} local={pred:.3f}")
            if (near and pred is not None and pred >= thr and near in ctx.content_by_text
                    and r.content != ctx.content_by_text[near]):
                wrong_content.append(short(p, 36))
        elif r.cache == "MISS":
            ctx.content_by_text[p] = r.content
            if orc:
                orc.add(p)

    n = len(rows)
    okrows = [x for x in rows if x["ok"]]
    hits = sum(1 for x in okrows if x["cache"] == "HIT")
    lats = [x["latency"] for x in okrows if x["cache"] == "HIT"]
    ctx.hit_latencies += lats
    ctx.tier_stats[tier] = {"n": n, "hits": hits, "lat": lats}
    rep.add("INFO", f"{tier}: {hits}/{n} HIT ({hits / max(n, 1):.0%})")
    if failed:
        rep.add("FAIL", f"{tier}: {len(failed)} request(s) failed", "; ".join(failed[:3]))
    if tier == "trivial":
        rep.add("FAIL" if missed else "PASS", "case/whitespace-only variants always HIT (normalisation works)",
                "; ".join(missed[:3]))
    if tier in ("hard_neg", "unrelated"):
        rep.add("FAIL" if false_pos else "PASS", f"{tier}: no false-positive HITs",
                "; ".join(false_pos[:4]))
        if stale:
            rep.add("INFO", f"{tier}: {len(stale)} exact leftovers from an earlier run (not counted as false positives)")
    if tier in ("close", "loose"):
        if ctx.oracle and ctx.oracle.synced:
            rep.add("FAIL" if wrong_exp else "PASS",
                    f"{tier}: gateway HIT/MISS matches local-model prediction at threshold {thr}",
                    "; ".join(wrong_exp[:3]) + (" (is the gateway using the same embedding model?)" if wrong_exp else ""))
        else:
            rep.add("INFO", f"{tier}: no oracle -> outcome reported only (install sentence-transformers for pass/fail)")
    if below_thr:
        rep.add("FAIL", "HIT reported with X-Similarity below threshold", "; ".join(below_thr[:3]))
    if no_hdr:
        rep.add("WARN", "HIT without an X-Similarity header", "; ".join(no_hdr[:3]))
    if drift:
        rep.add("WARN", "X-Similarity differs from local model by >0.02", "; ".join(drift[:3]))
    if wrong_content:
        rep.add("WARN", "HIT body differs from the body stored for the nearest prompt", "; ".join(wrong_content[:3]))
    return rows


def threshold_table(ctx: Ctx, rows: list[dict[str, Any]]) -> None:
    sims = [r["sim_to_base"] for r in rows if r.get("sim_to_base") is not None]
    if not sims:
        return
    arr = np.array(sims)
    print("\n  Similarity of close+loose probes to their base prompt (local model):")
    buckets = [(0.98, 1.01, ">= 0.98"), (0.95, 0.98, "0.95 - 0.98"), (0.90, 0.95, "0.90 - 0.95"), (0.0, 0.90, "< 0.90")]
    for lo, hi, label in buckets:
        c = int(((arr >= lo) & (arr < hi)).sum())
        print(f"    {label:<12} {c:3d}  {'#' * c}")
    print("\n  Threshold sensitivity (share of paraphrases that would HIT):")
    for t in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
        print(f"    threshold {t:.2f} -> {(arr >= t).mean():6.1%}")
    near = int((np.abs(arr - ctx.args.threshold) <= 0.03).sum())
    ctx.report.add("INFO", f"{near}/{len(arr)} paraphrases sit within +/-0.03 of the threshold ({ctx.args.threshold})")


async def phase_core(ctx: Ctx) -> None:
    rep = ctx.report
    await phase1_populate(ctx)
    await phase2_exact(ctx)

    banner(f"PHASE 3 - Semantic similarity at/near the {ctx.args.threshold:.0%} threshold")
    trivial = [(g.base, t) for g in GROUPS for t in g.trivial]
    close = [(g.base, c) for g in GROUPS for c in g.close]
    await probe_tier(ctx, "trivial", trivial)
    rows_close = await probe_tier(ctx, "close", close)

    banner("PHASE 4 - Borderline similarity (looser paraphrases, threshold sensitivity)")
    loose = [(g.base, l) for g in GROUPS for l in g.loose]
    rows_loose = await probe_tier(ctx, "loose", loose)
    if ctx.oracle:
        threshold_table(ctx, rows_close + rows_loose)

    banner("PHASE 5 - Different prompts (must NOT hit)")
    hard = [(g.base, h) for g in GROUPS for h in g.hard_neg]
    await probe_tier(ctx, "hard_neg", hard)
    await probe_tier(ctx, "unrelated", [("-", u) for u in UNRELATED])

    banner("PHASE 6 - Regression: base prompts after all that cache pollution")
    bad, lat = [], []
    for g in GROUPS:
        r = await ctx.send(g.base)
        if not (r.ok and r.hit and r.content == ctx.content_by_text.get(g.base)):
            bad.append(f"{short(g.base, 30)} cache={r.cache}")
        else:
            lat.append(r.latency_ms)
    rep.add("FAIL" if bad else "PASS", "original entries still HIT with unchanged bodies", "; ".join(bad[:3]))
    ctx.hit_latencies += lat

    if ctx.args.save_state:
        entries = [{"prompt": p, "content": ctx.content_by_text.get(p)} for p in ctx.corpus]
        Path(ctx.args.save_state).write_text(json.dumps(
            {"created": time.time(), "threshold": ctx.args.threshold, "entries": entries}, indent=2),
            encoding="utf-8")
        rep.add("INFO", f"saved snapshot of {len(entries)} entries to {ctx.args.save_state}")

    # Summary block (same spirit as the original script)
    banner("BENCHMARK SUMMARY")
    if ctx.miss_latencies:
        print(f"  Avg latency  MISS (upstream)   : {np.mean(ctx.miss_latencies):9.2f} ms")
    if ctx.hit_latencies:
        print(f"  Avg latency  HIT               : {np.mean(ctx.hit_latencies):9.2f} ms")
        print(f"  HIT p95 / p99                  : {np.percentile(ctx.hit_latencies, 95):.2f} / "
              f"{np.percentile(ctx.hit_latencies, 99):.2f} ms")
    if ctx.hit_latencies and ctx.miss_latencies:
        print(f"  Speedup factor                 : {np.mean(ctx.miss_latencies) / np.mean(ctx.hit_latencies):9.2f} x")
    print(f"\n  {'tier':<10} {'n':>5} {'hits':>5} {'hit-rate':>9} {'mean ms (hits)':>15}")
    for tier in ("exact", "trivial", "close", "loose", "hard_neg", "unrelated"):
        s = ctx.tier_stats.get(tier)
        if s:
            m = f"{np.mean(s['lat']):.1f}" if s["lat"] else "-"
            print(f"  {tier:<10} {s['n']:>5} {s['hits']:>5} {s['hits'] / max(s['n'], 1):>9.1%} {m:>15}")
    rep.metrics["tiers"] = {t: {"n": s["n"], "hits": s["hits"]} for t, s in ctx.tier_stats.items()}
    rep.metrics["miss_latency"] = lat_dict(ctx.miss_latencies)
    rep.metrics["hit_latency"] = lat_dict(ctx.hit_latencies)


# --------------------------------------------------------------------------- #
# Cache-key semantics
# --------------------------------------------------------------------------- #

async def phase_context(ctx: Ctx) -> None:
    rep = ctx.report
    banner("CONTEXT - what does the cache key actually include?")
    print("  Each probe sends the same last user message with ONE thing changed.\n"
          "  Ideal: second request MISSes. A HIT means the cache is blind to that field.\n")

    async def probe(name: str, first: dict[str, Any], second: dict[str, Any]) -> None:
        r1, r2 = await ctx.send(**first), await ctx.send(**second)
        if not (r1.ok and r2.ok):
            rep.add("WARN", name, f"requests failed ({r1.status or r1.error}, {r2.status or r2.error})")
        elif r1.hit:
            rep.add("INFO", name, "inconclusive: first request was already a HIT (warm cache)")
        elif r2.hit:
            rep.add("WARN", name, "second request served from cache -> cache key ignores this field")
        else:
            rep.add("PASS", name, "treated as distinct")

    u1 = f"Give me a one-sentence greeting. ({nonce()})"
    await probe("different system prompt",
                dict(prompt=u1, messages=[{"role": "system", "content": "You are a pirate. Talk like one."},
                                          {"role": "user", "content": u1}]),
                dict(prompt=u1, messages=[{"role": "system", "content": "You are a formal corporate lawyer."},
                                          {"role": "user", "content": u1}]))
    u2 = f"Name one prime number greater than one hundred. ({nonce()})"
    await probe("different model", dict(prompt=u2, model="gpt-3.5-turbo"), dict(prompt=u2, model="gpt-4o"))

    u3 = f"What about the second one? ({nonce()})"
    await probe("different conversation history, identical last message",
                dict(prompt=u3, messages=[{"role": "user", "content": "List three programming languages."},
                                          {"role": "assistant", "content": "Python, Go, Rust."},
                                          {"role": "user", "content": u3}]),
                dict(prompt=u3, messages=[{"role": "user", "content": "List three famous painters."},
                                          {"role": "assistant", "content": "Monet, Picasso, Dali."},
                                          {"role": "user", "content": u3}]))
    u4 = f"Invent a name for a new coffee shop. ({nonce()})"
    await probe("temperature 0.0 vs 1.5 (creative prompt)",
                dict(prompt=u4, extra={"temperature": 0.0}), dict(prompt=u4, extra={"temperature": 1.5}))

    prefix = " ".join(random.choices(WORDS, k=400))     # well past MiniLM's 256-token window
    await probe("long prompts identical for first ~400 words, different question at the end",
                dict(prompt="long-A", messages=[{"role": "user", "content": prefix + " Finally, what is the capital of Japan?"}]),
                dict(prompt="long-B", messages=[{"role": "user", "content": prefix + " Finally, how do I bake sourdough bread?"}]))


# --------------------------------------------------------------------------- #
# Error handling / robustness
# --------------------------------------------------------------------------- #

def error_cases(url: str, model: str) -> list[tuple[str, dict[str, Any], str]]:
    J = {"Content-Type": "application/json"}
    ok = [{"role": "user", "content": "hi"}]
    base = url.rsplit("/v1/", 1)[0]
    P = lambda body, **k: dict(method="POST", url=url, json=body, **k)  # noqa: E731
    return [
        ("malformed JSON", dict(method="POST", url=url, content=b'{"model":"x","messages":[', headers=J), "4xx"),
        ("empty body", dict(method="POST", url=url, content=b"", headers=J), "4xx"),
        ("JSON null body", dict(method="POST", url=url, content=b"null", headers=J), "4xx"),
        ("JSON array body", P([]), "4xx"),
        ("missing 'messages'", P({"model": model}), "4xx"),
        ("'messages' is a string", P({"model": model, "messages": "hello"}), "4xx"),
        ("'messages' is empty list", P({"model": model, "messages": []}), "4xx"),
        ("system-only messages (no user turn)", P({"model": model, "messages": [{"role": "system", "content": "x"}]}), "4xx"),
        ("message missing 'content'", P({"model": model, "messages": [{"role": "user"}]}), "4xx"),
        ("message is not an object", P({"model": model, "messages": [123]}), "4xx"),
        ("content is null", P({"model": model, "messages": [{"role": "user", "content": None}]}), "4xx"),
        ("empty-string content", P({"model": model, "messages": [{"role": "user", "content": ""}]}), "not5xx"),
        ("whitespace-only content", P({"model": model, "messages": [{"role": "user", "content": "  \n\t "}]}), "not5xx"),
        ("multimodal content parts (list)", P({"model": model, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi from parts"}]}]}), "not5xx"),
        ("missing 'model' field", P({"messages": ok}), "not5xx"),
        ("wrong Content-Type (text/plain)", dict(method="POST", url=url,
            content=json.dumps({"model": model, "messages": ok}).encode(), headers={"Content-Type": "text/plain"}), "not5xx"),
        ("GET on the POST endpoint", dict(method="GET", url=url), "4xx"),
        ("unknown path", dict(method="POST", url=base + "/v1/does-not-exist", json={"model": model, "messages": ok}), "4xx"),
        ("100k-character prompt", P({"model": model, "messages": [{"role": "user", "content": "lorem ipsum " * 8500}]}), "not5xx"),
        ("NUL and control characters", P({"model": model, "messages": [{"role": "user", "content": "a\u0000b\u0007c\u001bd"}]}), "not5xx"),
        ("SQL/shell-looking text", P({"model": model, "messages": [{"role": "user", "content": "'; DROP TABLE cache;-- $(rm -rf /) `id`"}]}), "not5xx"),
        ("unknown extra fields accepted", P({"model": model, "messages": ok, "temperature": 0.2, "top_p": 0.9, "user": "u-1"}), "2xx"),
        ("max_tokens has wrong type", P({"model": model, "messages": ok, "max_tokens": "abc"}), "not5xx"),
        ("stream=true", P({"model": model, "messages": ok, "stream": True}), "not5xx"),
    ]


async def phase_errors(ctx: Ctx) -> None:
    rep = ctx.report
    banner("ERROR HANDLING - malformed, hostile, and odd requests")
    for name, kw, expect in error_cases(ctx.url, ctx.args.model):
        try:
            r = await ctx.client.request(timeout=ctx.args.timeout, **kw)
        except Exception as e:  # noqa: BLE001
            rep.add("FAIL", name, f"connection error {type(e).__name__}: {e}")
            continue
        s = r.status_code
        if s >= 500:
            rep.add("FAIL", name, f"HTTP {s} (server error on bad input)")
        elif expect == "4xx" and not (400 <= s < 500):
            rep.add("WARN", name, f"HTTP {s} - invalid input was accepted")
        elif expect == "2xx" and not (200 <= s < 300):
            rep.add("WARN", name, f"HTTP {s} - expected success")
        else:
            rep.add("PASS", name, f"HTTP {s}")

    r = await ctx.send("Is the gateway still healthy after the error battery?")
    rep.add("PASS" if r.ok else "FAIL", "gateway still serves valid requests after the battery",
            f"HTTP {r.status}" if not r.ok else "")

    print("\n  Unicode / odd-text round trips (second request should HIT):")
    texts = {
        "emoji": "Explain how rockets \U0001f680 reach the moon \U0001f315 in simple words.",
        "CJK": "\u6cd5\u56fd\u7684\u9996\u90fd\u662f\u54ea\u91cc\uff1f",
        "Arabic (RTL)": "\u0645\u0627 \u0647\u064a \u0639\u0627\u0635\u0645\u0629 \u0641\u0631\u0646\u0633\u0627\u061f",
        "Devanagari": "\u092d\u093e\u0930\u0924 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 \u0915\u094d\u092f\u093e \u0939\u0948?",
        "zero-width chars": "What\u200b is the\u200d capital of Peru?",
        "combining accents": "Qu'est-ce que c'est le cafe\u0301 le plus ancien de Paris?",
    }
    for name, text in texts.items():
        r1, r2 = await ctx.send(text), await ctx.send(text)
        if not (r1.ok and r2.ok):
            rep.add("FAIL", f"unicode round trip: {name}", f"{r1.status or r1.error} / {r2.status or r2.error}")
        elif r2.hit:
            rep.add("PASS", f"unicode round trip: {name}")
        else:
            rep.add("FAIL", f"unicode round trip: {name}", "repeat was not a HIT")


# --------------------------------------------------------------------------- #
# Concurrency
# --------------------------------------------------------------------------- #

async def ensure_populated(ctx: Ctx) -> None:
    if all(g.base in ctx.content_by_text for g in GROUPS):
        return
    print("  (populating base prompts first)")
    for g in GROUPS:
        r = await ctx.send(g.base)
        if r.ok:
            ctx.content_by_text.setdefault(g.base, r.content)


async def phase_concurrency(ctx: Ctx) -> None:
    a, rep = ctx.args, ctx.report
    banner("CONCURRENCY - load levels, thundering herd, write burst")
    await ensure_populated(ctx)

    expected: dict[str, Optional[str]] = {}
    for g in GROUPS:
        expected[g.base] = ctx.content_by_text.get(g.base)
        for t in g.trivial:
            expected[t] = ctx.content_by_text.get(g.base)
    pool = list(expected)

    levels = [int(x) for x in a.concurrency_levels.split(",") if x.strip()]
    total = a.requests_per_level
    print(f"  {total} requests per level, {a.repeat_ratio:.0%} repeats of cached prompts, rest fresh prompts\n")
    print(f"  {'conc':>4} {'wall s':>7} {'req/s':>8} {'err':>4} {'hit%':>6}   {'HIT p50/p95/p99 ms':<22} {'MISS p50/p95/p99 ms':<22}")
    total_err = total_corrupt = 0
    for c in levels:
        sem = asyncio.Semaphore(c)
        out: list[tuple[str, str, Resp]] = []

        async def worker() -> None:
            async with sem:
                if random.random() < a.repeat_ratio:
                    p, kind = random.choice(pool), "repeat"
                else:
                    p, kind = fresh_prompt(), "fresh"
                out.append((kind, p, await ctx.send(p)))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(total)))
        wall = time.perf_counter() - t0

        errs = [r for _, _, r in out if not r.ok]
        hits = [r.latency_ms for _, _, r in out if r.ok and r.hit]
        miss = [r.latency_ms for _, _, r in out if r.ok and not r.hit]
        corrupt = [p for kind, p, r in out if kind == "repeat" and r.ok and r.hit
                   and expected.get(p) is not None and r.content != expected[p]]
        total_err += len(errs)
        total_corrupt += len(corrupt)

        def trio(v: list[float]) -> str:
            return "-" if not v else f"{np.percentile(v, 50):.0f}/{np.percentile(v, 95):.0f}/{np.percentile(v, 99):.0f}"

        print(f"  {c:>4} {wall:7.2f} {total / wall:8.1f} {len(errs):>4} {len(hits) / max(len(out), 1):6.0%}   "
              f"{trio(hits):<22} {trio(miss):<22}")
        rep.metrics[f"concurrency_{c}"] = {"rps": total / wall, "errors": len(errs),
                                           "hit": lat_dict(hits), "miss": lat_dict(miss)}
    rep.add("FAIL" if total_err else "PASS", "no errors/timeouts at any concurrency level",
            f"{total_err} failed requests" if total_err else "")
    rep.add("FAIL" if total_corrupt else "PASS", "cached bodies intact under concurrency (no cross-talk)",
            f"{total_corrupt} wrong bodies" if total_corrupt else "")

    p = fresh_prompt()
    rs = await asyncio.gather(*(ctx.send(p) for _ in range(a.herd_size)))
    misses = sum(1 for r in rs if r.ok and not r.hit)
    errs = sum(1 for r in rs if not r.ok)
    rep.add("FAIL" if errs else "PASS", f"thundering herd: {a.herd_size} identical concurrent requests all answered",
            f"{errs} errors" if errs else "")
    rep.add("INFO", f"thundering herd: {misses}/{a.herd_size} were MISSes",
            "no request coalescing - one upstream call each" if misses > 1 else "single-flight behaviour")
    await asyncio.sleep(0.3)
    r = await ctx.send(p)
    rep.add("PASS" if r.hit else "FAIL", "prompt from the herd is cached afterwards")

    burst = list({fresh_prompt() for _ in range(a.write_burst)})
    await asyncio.gather(*(ctx.send(q) for q in burst))
    await asyncio.sleep(0.5)
    again = [await ctx.send(q) for q in burst]
    lost = sum(1 for r in again if not (r.ok and r.hit))
    rep.add("FAIL" if lost else "PASS", f"write burst durability: {len(burst)} concurrent distinct writes all retrievable",
            f"{lost} lost" if lost else "")


# --------------------------------------------------------------------------- #
# TTL
# --------------------------------------------------------------------------- #

async def countdown(seconds: float, label: str) -> None:
    end = time.monotonic() + seconds
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return
        print(f"    ...{label}: {left:5.0f}s left")
        await asyncio.sleep(min(10, left))


async def phase_ttl(ctx: Ctx) -> None:
    a, rep = ctx.args, ctx.report
    banner(f"TTL - entries must expire after {a.ttl_seconds}s")
    ttl = a.ttl_seconds
    pa, pb = fresh_prompt(), fresh_prompt()
    while pb == pa:
        pb = fresh_prompt()
    ra, rb = await ctx.send(pa), await ctx.send(pb)
    if ra.hit or rb.hit:
        rep.add("WARN", "TTL: probe prompts were already cached - flush and retry for a clean result")
        return
    t_store = time.monotonic()
    await countdown(ttl / 2, "waiting until half TTL")
    mid = await ctx.send(pa)
    rep.add("PASS" if mid.hit else "FAIL", f"entry A still cached at ~{ttl / 2:.0f}s (before expiry)")
    await countdown(max(0.0, ttl + a.ttl_margin - (time.monotonic() - t_store)), "waiting for expiry")
    ea, eb = await ctx.send(pa), await ctx.send(pb)
    rep.add("PASS" if (eb.ok and not eb.hit) else "FAIL", f"entry B (never re-read) expired after {ttl}s",
            "" if not eb.hit else "still HIT - TTL not applied to the entry or the vector index")
    if ea.hit and not eb.hit:
        rep.add("INFO", "entry A (read at half-TTL) outlived B: a HIT refreshes the TTL (sliding expiry)")
    elif not ea.hit and ea.ok:
        rep.add("PASS", "entry A expired too (fixed expiry, reads do not extend TTL)")
    again = await ctx.send(pb)
    rep.add("PASS" if (again.ok and again.hit) else "FAIL", "expired prompt is re-cached on the next MISS")


# --------------------------------------------------------------------------- #
# Offline sweep / embedding model comparison
# --------------------------------------------------------------------------- #

def phase_sweep(ctx: Ctx) -> None:
    a, rep = ctx.args, ctx.report
    banner("SWEEP (offline) - threshold vs. recall / false positives, per embedding model")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        rep.add("INFO", "sweep skipped: pip install sentence-transformers")
        return
    tiers: dict[str, list[tuple[str, str]]] = {k: [] for k in ("trivial", "close", "loose", "hard_neg", "unrelated")}
    for g in GROUPS:
        for t in ("trivial", "close", "loose", "hard_neg"):
            tiers[t] += [(g.base, p) for p in getattr(g, t)]
        tiers["unrelated"] += [(g.base, u) for u in UNRELATED]
    texts = sorted({norm(x) for pairs in tiers.values() for pair in pairs for x in pair})
    idx = {t: i for i, t in enumerate(texts)}
    thresholds = [round(float(x), 2) for x in np.arange(0.80, 0.995, 0.01)] + [0.995]

    for name in [m.strip() for m in a.sweep_models.split(",") if m.strip()]:
        print(f"\n  Model: {name}")
        try:
            model = SentenceTransformer(name)
        except Exception as e:  # noqa: BLE001
            rep.add("WARN", f"could not load {name}", str(e)[:80])
            continue
        dim = model.get_sentence_embedding_dimension()
        emb = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        sims = {t: np.array([float(emb[idx[norm(x)]] @ emb[idx[norm(y)]]) for x, y in pairs])
                for t, pairs in tiers.items()}
        print(f"  dimension = {dim}  (the Redis HNSW index DIM must match this)")
        print(f"  {'tier':<10} {'mean':>6} {'min':>6} {'max':>6}")
        for t, v in sims.items():
            print(f"  {t:<10} {v.mean():6.3f} {v.min():6.3f} {v.max():6.3f}")
        worst = sorted(zip(sims["hard_neg"], tiers["hard_neg"]), key=lambda z: -z[0])[:3]
        print("  Most dangerous hard negatives (highest similarity, different answer):")
        for s, (b, p) in worst:
            print(f"    {s:.3f}  '{short(b, 34)}'  vs  '{short(p, 34)}'")
        print(f"\n  {'thr':>5} {'trivial':>8} {'close':>8} {'loose':>8} | {'hardneg FP':>10} {'unrel FP':>9}")
        for t in thresholds:
            print(f"  {t:5.3f} {(sims['trivial'] >= t).mean():8.0%} {(sims['close'] >= t).mean():8.0%} "
                  f"{(sims['loose'] >= t).mean():8.0%} | {(sims['hard_neg'] >= t).mean():10.1%} "
                  f"{(sims['unrelated'] >= t).mean():9.2%}")
        safe = [t for t in thresholds if (sims["hard_neg"] >= t).sum() == 0 and (sims["unrelated"] >= t).sum() == 0]
        if safe:
            t = min(safe)
            rep.add("INFO", f"{name}: lowest threshold with zero false positives on this dataset = {t:.3f}",
                    f"recall: close {(sims['close'] >= t).mean():.0%}, loose {(sims['loose'] >= t).mean():.0%}")
        else:
            rep.add("WARN", f"{name}: no tested threshold gives zero false positives")


# --------------------------------------------------------------------------- #
# Verify (post-restart / post-model-change)
# --------------------------------------------------------------------------- #

async def phase_verify(ctx: Ctx) -> None:
    rep = ctx.report
    banner("VERIFY - re-query a saved snapshot")
    path = Path(ctx.args.state)
    if not path.exists():
        rep.add("FAIL", f"state file {path} not found (create it with --mode core --save-state)")
        return
    snap = json.loads(path.read_text(encoding="utf-8"))
    entries = snap["entries"]
    results = [(e, await ctx.send(e["prompt"])) for e in entries]
    errs = [r for _, r in results if not r.ok]
    hits = [(e, r) for e, r in results if r.ok and r.hit]
    changed = [e["prompt"] for e, r in hits if r.content != e.get("content")]
    rep.add("INFO", f"{len(hits)}/{len(entries)} entries HIT, {len(errs)} errors, "
                    f"{len(results) - len(hits) - len(errs)} MISS")
    if errs and len(errs) >= len(entries) // 2:
        rep.add("FAIL", "most requests errored",
                "typical after an embedding-model change with a different vector dimension: flush the index "
                f"(first error: {errs[0].status or errs[0].error})")
    elif errs:
        rep.add("FAIL", f"{len(errs)} requests errored", "; ".join(short(r.prompt, 28) for r in errs[:3]))
    rep.add("PASS" if len(hits) == len(entries) else "FAIL", "all snapshot entries survived (restart persistence / SHA-256 keys)",
            "" if len(hits) == len(entries) else "misses mean entries were lost or the embedding space changed")
    rep.add("FAIL" if changed else "PASS", "cached bodies unchanged since the snapshot",
            "; ".join(short(p, 30) for p in changed[:3]))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def flush_redis(prefix: str, url: str) -> None:
    import redis  # pip install redis
    r = redis.Redis.from_url(url)
    n = 0
    for k in r.scan_iter(match=f"{prefix}*", count=500):
        r.delete(k)
        n += 1
    print(f"Flushed {n} Redis keys matching '{prefix}*'")


ALL_MODES = ["core", "context", "errors", "concurrency", "ttl", "sweep"]


async def main_async(args: argparse.Namespace) -> int:
    modes = ALL_MODES if "all" in args.mode else args.mode
    report = Report()

    if args.flush_prefix:
        flush_redis(args.flush_prefix, args.redis_url)

    oracle = None
    need_oracle = any(m in modes for m in ("core",)) and not args.no_oracle
    if need_oracle:
        try:
            print(f"Loading local embedding model for oracle predictions: {args.oracle_model} ...")
            oracle = Oracle(args.oracle_model)
        except ImportError:
            print("sentence-transformers not installed -> running without oracle (pip install sentence-transformers)")
        except Exception as e:  # noqa: BLE001
            print(f"Could not load oracle model ({e}) -> running without oracle")

    max_conc = max([int(x) for x in args.concurrency_levels.split(",") if x.strip()] + [args.herd_size, 10])
    limits = httpx.Limits(max_connections=max_conc + 20, max_keepalive_connections=max_conc + 20)
    print(f"Benchmark target: {args.url}\nModes: {', '.join(modes)}   threshold={args.threshold}")

    async with httpx.AsyncClient(limits=limits) as client:
        ctx = Ctx(args, client, report, oracle)
        probe = await ctx.send("Connectivity check: say hello.")
        if probe.error:
            print(f"\nCannot reach the gateway: {probe.error}")
            print("Make sure it is running (uvicorn src.main:app) and Redis Stack is accessible.")
            return 2

        if "core" in modes:
            await phase_core(ctx)
        if "context" in modes:
            await phase_context(ctx)
        if "errors" in modes:
            await phase_errors(ctx)
        if "concurrency" in modes:
            await phase_concurrency(ctx)
        if "ttl" in modes:
            if args.ttl_seconds:
                await phase_ttl(ctx)
            else:
                banner("TTL")
                report.add("INFO", "ttl skipped: pass --ttl-seconds N (run the gateway with REDIS_TTL_SECONDS=N)")
        if "verify" in modes:
            await phase_verify(ctx)
    if "sweep" in modes:
        phase_sweep(ctx)

    banner("OVERALL")
    print(f"  PASS={report.count('PASS')}  FAIL={report.count('FAIL')}  WARN={report.count('WARN')}  INFO={report.count('INFO')}")
    for c in report.checks:
        if c["status"] == "FAIL":
            print(f"  FAIL: {c['name']}  {c['detail']}")
    warns = [c for c in report.checks if c["status"] == "WARN"]
    if warns:
        print("  Warnings (design observations - review, not necessarily bugs):")
        for c in warns:
            print(f"    - {c['name']}  {c['detail']}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"args": vars(args), "metrics": report.metrics, "checks": report.checks}, indent=2, default=str),
            encoding="utf-8")
        print(f"\n  JSON report written to {args.json_out}")
    return 1 if report.count("FAIL") else 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extensive benchmark for the semantic cache gateway",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--mode", nargs="+", default=["all"],
                   choices=["all", "core", "context", "errors", "concurrency", "ttl", "sweep", "verify"])
    p.add_argument("--threshold", type=float, default=0.98, help="gateway SIMILARITY_THRESHOLD")
    p.add_argument("--band", type=float, default=0.005,
                   help="oracle predictions within +/-band of the threshold are treated as ambiguous")
    p.add_argument("--model", default="gpt-3.5-turbo", help="'model' field sent in requests")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--repeats", type=int, default=3, help="exact-repeat rounds in phase 2")
    p.add_argument("--scale", type=int, default=0, help="extra synthetic prompts to enlarge the index (HNSW recall check)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--oracle-model", default=DEFAULT_EMBED_MODEL, help="must match the gateway's EMBEDDING_MODEL")
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--concurrency-levels", default="1,5,10,25,50")
    p.add_argument("--requests-per-level", type=int, default=200)
    p.add_argument("--repeat-ratio", type=float, default=0.8)
    p.add_argument("--herd-size", type=int, default=20)
    p.add_argument("--write-burst", type=int, default=50)
    p.add_argument("--ttl-seconds", type=int, default=0, help="gateway's REDIS_TTL_SECONDS (enables the ttl test)")
    p.add_argument("--ttl-margin", type=float, default=3.0)
    p.add_argument("--sweep-models", default=DEFAULT_EMBED_MODEL, help="comma-separated models for --mode sweep")
    p.add_argument("--save-state", default="", help="write a snapshot after core (for --mode verify)")
    p.add_argument("--state", default="state.json", help="snapshot used by --mode verify")
    p.add_argument("--flush-prefix", default="", help="delete Redis keys with this prefix before running (needs `redis`)")
    p.add_argument("--redis-url", default="redis://localhost:6379")
    p.add_argument("--json-out", default="")
    return p.parse_args()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _args = parse_args()
    random.seed(_args.seed)
    try:
        sys.exit(asyncio.run(main_async(_args)))
    except KeyboardInterrupt:
        sys.exit(130)
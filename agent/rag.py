import json
import re
from pathlib import Path
from typing import List, Dict

KB_PATH = Path(__file__).parent.parent / "knowledge_base.json"

def _load_knowledge_base() -> dict:
    if not KB_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found at: {KB_PATH}")
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def _build_chunks(kb: dict) -> List[Dict[str, str]]:
    chunks = []

    chunks.append({
        "title": "About AutoStream",
        "content": f"{kb['product_name']}: {kb['tagline']}"
    })

    for plan in kb.get("plans", []):
        feature_list = ", ".join(plan["features"])
        chunks.append({
            "title": plan["name"],
            "content": (
                f"{plan['name']}: ${plan['price_monthly']}/month. "
                f"Videos: {plan['videos_per_month']}. "
                f"Resolution: {plan['resolution']}. "
                f"Features: {feature_list}."
            )
        })

    for policy in kb.get("policies", []):
        chunks.append({
            "title": policy["topic"],
            "content": f"{policy['topic']}: {policy['detail']}"
        })

    for faq in kb.get("faq", []):
        chunks.append({
            "title": faq["question"],
            "content": f"Q: {faq['question']} A: {faq['answer']}"
        })

    return chunks

_KB = _load_knowledge_base()
_CHUNKS = _build_chunks(_KB)

def _score_chunk(chunk: Dict[str, str], query: str) -> int:
    query_words = set(re.findall(r"\w+", query.lower()))
    chunk_text = (chunk["title"] + " " + chunk["content"]).lower()
    return sum(1 for word in query_words if word in chunk_text)

def retrieve(query: str, top_k: int = 3) -> str:
    scored = [(chunk, _score_chunk(chunk, query)) for chunk in _CHUNKS]

    top_chunks = [
        chunk for chunk, score in sorted(scored, key=lambda x: -x[1])
        if score > 0
    ][:top_k]

    if not top_chunks:
        return "No specific information found in the knowledge base for this query."

    context_parts = []
    for i, chunk in enumerate(top_chunks, 1):
        context_parts.append(f"[Source {i} - {chunk['title']}]\n{chunk['content']}")

    return "\n\n".join(context_parts)

def get_full_knowledge_summary() -> str:
    kb = _KB
    plans_summary = ", ".join(
        f"{p['name']} (${p['price_monthly']}/mo)" for p in kb["plans"]
    )
    return (
        f"AutoStream offers: {plans_summary}. "
        f"Policies include: refund within 7 days, 24/7 support on Pro plan only."
    )
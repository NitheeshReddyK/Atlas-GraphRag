import json
import re
import time
import concurrent.futures
from groq import Groq
import ollama
from app.core.config import settings


# ── Constants ─────────────────────────────────────────────────────────────────

MAX_RETRIES = 3
RETRY_BACKOFF = [2, 5, 10]  # seconds between retries

SYSTEM_PROMPT = (
    "You are a knowledge graph expert. "
    "Always return valid JSON only. No markdown. No explanation. No extra text."
)

EXTRACT_PROMPT = """Extract entities and relationships from the text below.

STRICT RULES:
1. Entities: only specific, meaningful things — people, orgs, technologies, products, locations, events, concepts with proper names.
2. Do NOT extract: pronouns, articles, numbers alone, vague words (system, process, thing, it, this).
3. Entity name: full canonical name exactly as it appears. No abbreviations unless the text uses them exclusively.
4. Relationships: UPPERCASE_WITH_UNDERSCORES. Specific verbs only (DEVELOPED_BY, CERTIFIED_IN, LOCATED_IN, AUTHORED_BY).
5. Only extract relationships explicitly stated or strongly implied. Never invent.
6. source and target MUST exactly match a name in the entities list. No exceptions.

Return ONLY this JSON structure:
{{
  "entities": [
    {{"name": "exact name", "type": "PERSON|ORG|TECH|CONCEPT|LOCATION|EVENT|PRODUCT"}}
  ],
  "relationships": [
    {{"source": "entity name", "target": "entity name", "type": "RELATIONSHIP_TYPE"}}
  ]
}}

Text:
{text}"""

NORMALIZE_RELATIONS_PROMPT = """You are a knowledge graph expert. 
Below is a list of relationship types extracted from a document.
Some mean the same thing but have different names.

Merge semantically identical relationship types into one canonical name.
Choose the most descriptive, specific name as the canonical form.

Return ONLY a JSON object mapping each original type to its canonical form:
{{
  "CREATED_BY": "DEVELOPED_BY",
  "BUILT_BY": "DEVELOPED_BY",
  "DEVELOPED_BY": "DEVELOPED_BY",
  ...
}}

Relationship types:
{rel_types}"""

RESOLVE_ENTITIES_PROMPT = """You are a knowledge graph expert.
Below is a list of entity names extracted from a document.
Some refer to the same real-world entity but appear in different forms.

Merge aliases into one canonical name (the most complete, formal version).
Only merge when you are certain they refer to the same entity.

Return ONLY a JSON object mapping each name to its canonical form.
If a name is already canonical, map it to itself:
{{
  "ML": "Machine Learning",
  "Machine Learning": "Machine Learning",
  "Google LLC": "Google",
  "Google": "Google",
  ...
}}

Entity names:
{entity_names}"""


# ── LLM call with retry + backoff ─────────────────────────────────────────────

def _llm_call(prompt: str, max_tokens: int = 2048) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            if settings.LLM_MODE == "online":
                client = Groq(api_key=settings.GROQ_API_KEY)
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            else:
                response = ollama.chat(
                    model="phi4-mini",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = response.message.content
                return content if content is not None else ""

        except Exception as e:
            err = str(e).lower()
            if "rate" in err or "429" in err:
                wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                print(f"Rate limited. Retrying in {wait}s... (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                print(f"LLM error (attempt {attempt+1}): {e}")
                if attempt == MAX_RETRIES - 1:
                    return ""
                time.sleep(RETRY_BACKOFF[attempt])

    return ""


def _parse_json(raw: str) -> dict | list | None:
    """Strip markdown fences and parse JSON. Returns None on failure."""
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        # Try to extract JSON object/array from noisy output
        match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', raw)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass
    return None


# ── Extraction ────────────────────────────────────────────────────────────────

def _extract_from_chunk(text: str) -> dict:
    prompt = EXTRACT_PROMPT.format(text=text[:4000])
    for attempt in range(MAX_RETRIES):
        raw = _llm_call(prompt)
        parsed = _parse_json(raw)
        if (
            isinstance(parsed, dict)
            and "entities" in parsed
            and "relationships" in parsed
            and isinstance(parsed["entities"], list)
            and isinstance(parsed["relationships"], list)
        ):
            return parsed
        print(f"Invalid extraction response (attempt {attempt+1}), retrying...")
        time.sleep(1)
    return {"entities": [], "relationships": []}


# ── Post-processing passes ────────────────────────────────────────────────────

def _normalize_relation_types(rel_types: list[str]) -> dict[str, str]:
    """
    LLM pass: merge semantically identical relation types into one canonical name.
    e.g. DEVELOPED_BY, CREATED_BY, BUILT_BY → DEVELOPED_BY
    """
    if not rel_types or len(rel_types) <= 1:
        return {r: r for r in rel_types}

    prompt = NORMALIZE_RELATIONS_PROMPT.format(rel_types="\n".join(rel_types))
    raw = _llm_call(prompt, max_tokens=1024)
    parsed = _parse_json(raw)

    if isinstance(parsed, dict):
        # Ensure every input type has a mapping (fallback to itself)
        # Guard: LLM may return null/None values — fall back to original
        return {r: (parsed.get(r) if isinstance(parsed.get(r), str) and parsed.get(r).strip() else r) for r in rel_types}

    return {r: r for r in rel_types}


def _resolve_entities(entity_names: list[str]) -> dict[str, str]:
    """
    LLM pass: merge entity aliases into canonical names.
    e.g. "ML" → "Machine Learning", "Google LLC" → "Google"
    """
    if not entity_names or len(entity_names) <= 1:
        return {n: n for n in entity_names}

    # Process in batches of 100 — LLMs struggle with huge lists
    mapping = {}
    batch_size = 100
    for i in range(0, len(entity_names), batch_size):
        batch = entity_names[i:i + batch_size]
        prompt = RESOLVE_ENTITIES_PROMPT.format(entity_names="\n".join(batch))
        raw = _llm_call(prompt, max_tokens=2048)
        parsed = _parse_json(raw)
        if isinstance(parsed, dict):
            for name in batch:
                val = parsed.get(name, name)
                # Guard: LLM may return null/None — fall back to original name
                mapping[name] = val if isinstance(val, str) and val.strip() else name
        else:
            for name in batch:
                mapping[name] = name

    return mapping


# ── Normalization helpers ─────────────────────────────────────────────────────

def _normalize_key(name: str) -> str:
    if not isinstance(name, str):
        return ""
    return re.sub(r'\s+', ' ', name.strip()).lower()


def _is_noise(name: str) -> bool:
    if not isinstance(name, str):
        return True
    n = name.strip()
    if len(n) < 2:
        return True
    if re.fullmatch(r'[\d\s\.\-\/\(\)]+', n):
        return True
    if re.fullmatch(r'(the|a|an|it|this|that|he|she|they|we|i|its|their)', n, re.I):
        return True
    return False


def _clean_rel_type(rel_type: str) -> str:
    if not isinstance(rel_type, str):
        return "RELATED_TO"
    return re.sub(r'[\s\-]+', '_', rel_type.strip().upper())


# ── Main assembly ─────────────────────────────────────────────────────────────

def _assemble_graph(raw_entities: list, raw_relationships: list) -> dict:
    """
    Full cleaning pipeline:
    1. Noise filter
    2. Entity dedup (case-insensitive)
    3. Entity resolution (LLM alias merging)
    4. Relation type normalization (LLM semantic merging)
    5. Relationship validation and dedup
    """

    # Step 1+2: noise filter + case-insensitive dedup
    entity_map = {}  # normalized_key → canonical display name + type
    for e in raw_entities:
        if not isinstance(e, dict) or "name" not in e or "type" not in e:
            continue
        if not isinstance(e["name"], str) or not isinstance(e["type"], str):
            continue
        name = e["name"].strip()
        if _is_noise(name):
            continue
        key = _normalize_key(name)
        if key not in entity_map:
            entity_map[key] = {"name": name, "type": e["type"]}

    # Step 3: entity resolution — merge aliases
    all_names = [v["name"] for v in entity_map.values()]
    alias_map = _resolve_entities(all_names)  # original_name → canonical_name

    # Rebuild entity_map using canonical names
    resolved_map = {}  # canonical_name_lower → {name, type}
    for key, meta in entity_map.items():
        raw_canonical = alias_map.get(meta["name"], meta["name"])
        canonical = (raw_canonical.strip() if isinstance(raw_canonical, str) and raw_canonical else meta["name"])
        canonical_key = _normalize_key(canonical)
        if canonical_key not in resolved_map:
            resolved_map[canonical_key] = {"name": canonical, "type": meta["type"]}

    # Step 4: relation type normalization
    raw_rel_types = list({_clean_rel_type(r["type"]) for r in raw_relationships
                          if isinstance(r, dict) and "type" in r})
    rel_type_map = _normalize_relation_types(raw_rel_types)  # old → canonical

    # Step 5: validate + dedup relationships
    # Build name → canonical lookup
    name_to_canonical = {}
    for meta in entity_map.values():
        raw_canonical = alias_map.get(meta["name"], meta["name"])
        canonical = (raw_canonical.strip() if isinstance(raw_canonical, str) and raw_canonical else meta["name"])
        name_to_canonical[_normalize_key(meta["name"])] = canonical
        name_to_canonical[_normalize_key(canonical)] = canonical

    seen_rels = set()
    clean_rels = []
    for r in raw_relationships:
        if not isinstance(r, dict) or not all(k in r for k in ["source", "target", "type"]):
            continue
        # Guard: LLM may return null for source/target/type
        if not isinstance(r["source"], str) or not isinstance(r["target"], str) or not isinstance(r["type"], str):
            continue

        src_key = _normalize_key(r["source"])
        tgt_key = _normalize_key(r["target"])

        src_canonical = name_to_canonical.get(src_key)
        tgt_canonical = name_to_canonical.get(tgt_key)

        # Drop if either endpoint unknown or self-loop
        if not src_canonical or not tgt_canonical:
            continue
        if _normalize_key(src_canonical) == _normalize_key(tgt_canonical):
            continue

        rel_type = rel_type_map.get(_clean_rel_type(r["type"]), _clean_rel_type(r["type"]))

        triple = (_normalize_key(src_canonical), _normalize_key(tgt_canonical), rel_type)
        if triple not in seen_rels:
            seen_rels.add(triple)
            clean_rels.append({
                "source": src_canonical,
                "target": tgt_canonical,
                "type": rel_type,
            })

    return {
        "entities": list(resolved_map.values()),
        "relationships": clean_rels,
    }


# ── Public entry point ────────────────────────────────────────────────────────

def build_graph_from_documents(documents: list, progress_bar=None) -> dict:
    total = len(documents)

    # Adaptive batch size — larger batches for bigger docs to reduce API calls
    if total <= 5:
        batch_size = 1
    elif total <= 20:
        batch_size = 2
    else:
        batch_size = 3

    # Adaptive parallelism — back off workers for large docs to avoid rate limits
    if total <= 20:
        max_workers = 8
    elif total <= 100:
        max_workers = 5
    else:
        max_workers = 3

    batches = [documents[i:i + batch_size] for i in range(0, total, batch_size)]
    total_batches = len(batches)
    combined_texts = [
        "\n\n---\n\n".join([doc.page_content for doc in batch])
        for batch in batches
    ]

    print(f"Graph building: {total} chunks → {total_batches} batches "
          f"(batch_size={batch_size}, workers={max_workers})")

    raw_entities, raw_relationships = [], []
    completed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_extract_from_chunk, text): i
            for i, text in enumerate(combined_texts)
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            raw_entities.extend(result.get("entities", []))
            raw_relationships.extend(result.get("relationships", []))
            completed += 1
            if progress_bar:
                pct = int((completed / total_batches) * 75)  # reserve 25% for post-processing
                progress_bar.progress(pct, text=f"Extracting... {completed}/{total_batches} batches")

    if progress_bar:
        progress_bar.progress(80, text="Resolving entities...")

    result = _assemble_graph(raw_entities, raw_relationships)

    if progress_bar:
        progress_bar.progress(100, text="Graph complete.")

    print(f"Graph built: {len(result['entities'])} entities, {len(result['relationships'])} relationships")
    return result
import argparse
import json
import os
import faiss
import subprocess
import torch
import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional, Any

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. NYT-10 ONTOLOGY & MAPPING
# ==========================================
NYT_ONTOLOGY = {
    "NA": "No valid relation exists between the subject and object.",
    "/location/location/contains": "Subject (Location) geographically contains Object (Location).",
    "/people/person/nationality": "Subject (Person) holds citizenship or nationality of Object (Country).",
    "/people/person/place_lived": "Subject (Person) has lived in Object (Location).",
    "/business/person/company": "Subject (Person) works for, leads, or is employed by Object (Company).",
    "/location/country/capital": "Subject (Country) has Object (City) as its capital.",
    "/location/neighborhood/neighborhood_of": "Subject (Neighborhood) is located within Object (Larger Location/City).",
    "/people/person/place_of_birth": "Subject (Person) was born in Object (Location).",
    "/location/country/administrative_divisions": "Subject (Country) contains Object (State/Province/Division).",
    "/location/administrative_division/country": "Subject (State/Province/Division) is part of Object (Country).",
    "/people/deceased_person/place_of_death": "Subject (Deceased Person) died in Object (Location).",
    "/people/person/children": "Subject (Person) is the parent of Object (Person).",
    "/business/company/founders": "Subject (Company) was founded by Object (Person).",
    "/business/company/place_founded": "Subject (Company) was founded in Object (Location).",
    "/business/company_shareholder/major_shareholder_of": "Subject (Person/Company) is a major shareholder of Object (Company).",
    "/sports/sports_team_location/teams": "Subject (Location) is the home of Object (Sports Team).",
    "/sports/sports_team/location": "Subject (Sports Team) is located in Object (Location).",
    "/business/company/major_shareholders": "Subject (Company) is owned in large part by Object (Person/Company).",
    "/people/person/religion": "Subject (Person) practices Object (Religion).",
    "/business/company/advisors": "Subject (Company) is advised by Object (Person).",
    "/people/ethnicity/geographic_distribution": "Subject (Ethnicity) is geographically distributed or commonly found in Object (Location).",
    "/people/person/ethnicity": "Subject (Person) belongs to Object (Ethnicity).",
    "/people/ethnicity/people": "Subject (Ethnicity) includes Object (Person).",
    "/people/person/profession": "Subject (Person) works as Object (Profession).",
    "/business/company/industry": "Subject (Company) operates in Object (Industry)."
}

ontology_keys = list(NYT_ONTOLOGY.keys())
ID_TO_LABEL = {f"R{i}": label for i, label in enumerate(ontology_keys)}
LABEL_TO_ID = {label: r_id for r_id, label in ID_TO_LABEL.items()}


def build_mapped_ontology_str() -> str:
    return "\n".join([f"{k}: {NYT_ONTOLOGY[v]}" for k, v in ID_TO_LABEL.items()])


MAPPED_ONTOLOGY_STR = build_mapped_ontology_str()


# ==========================================
# 2. SMALL TEXT / LABEL UTILITIES
# ==========================================
def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.lower().strip()
    text = text.replace("`", "").replace('"', "").replace("'", "")
    text = re.sub(r"[\u200b-\u200f\uFEFF]", "", text)
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_code_fences(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"^```(?:json|text)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)
    return t.strip()


def safe_first_relation_mention(item: dict) -> dict:
    rms = item.get("relationMentions", [])
    if isinstance(rms, list) and rms:
        return rms[0] if isinstance(rms[0], dict) else {}
    return {}


def get_relation_label(item: dict) -> str:
    rm0 = safe_first_relation_mention(item)
    return rm0.get("label", "NA") or "NA"


def get_retrieval_text(item: dict) -> str:
    rm0 = safe_first_relation_mention(item)
    sent = item.get("sentText", "")
    subj = rm0.get("em1Text", "")
    obj = rm0.get("em2Text", "")
    return f"{sent} [SUBJ] {subj} [OBJ] {obj}"


def flatten_relation_mentions(dataset: List[dict]) -> List[dict]:
    flat = []
    for item in dataset:
        sent = item.get("sentText", "")
        rms = item.get("relationMentions", [])
        if not isinstance(rms, list):
            continue

        for rm in rms:
            if not isinstance(rm, dict):
                continue
            flat.append({
                "sentText": sent,
                "relationMentions": [rm],
            })
    return flat


def save_dataset(filepath: str, dataset: List[dict]):
    with open(filepath, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_alias_to_label_map(native_to_eng: Optional[dict]) -> Dict[str, str]:
    alias_to_label: Dict[str, str] = {}

    for eng_label in NYT_ONTOLOGY.keys():
        alias_to_label[normalize_text(eng_label)] = eng_label
        last_part = eng_label.split("/")[-1].replace("_", " ")
        alias_to_label[normalize_text(last_part)] = eng_label

    if native_to_eng:
        for native_label, eng_label in native_to_eng.items():
            alias_to_label[normalize_text(native_label)] = eng_label

    alias_to_label[normalize_text("NA")] = "NA"
    alias_to_label[normalize_text("No valid relation exists between the subject and object.")] = "NA"
    return alias_to_label


def update_existing_relation_mention(
    item: dict,
    mention_idx: int,
    native_pred_text: str,
):
    """
    Update only an existing relation mention in place.
    This preserves all other fields in the test file and never creates new entries.
    """
    rms = item.get("relationMentions", None)
    if not isinstance(rms, list):
        return
    if mention_idx < 0 or mention_idx >= len(rms):
        return
    if not isinstance(rms[mention_idx], dict):
        return

    rms[mention_idx]["label"] = native_pred_text


# ==========================================
# 3. LABEL MAP LOADER
# ==========================================
def load_maps(map_path: str):
    if not os.path.exists(map_path):
        return None, None

    logging.info(f"Loading label maps from: {map_path}")
    with open(map_path, "r", encoding="utf-8") as f:
        eng_to_native = json.load(f)

    native_to_eng = {v: k for k, v in eng_to_native.items()}
    native_to_eng["NA"] = "NA"
    eng_to_native["NA"] = "NA"

    return eng_to_native, native_to_eng


# ==========================================
# 4. DATA & FAISS HELPERS
# ==========================================
def build_dataset(filepath: str):
    logging.info(f"Loading data from {filepath}...")
    with open(filepath, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def create_faiss_index(train_pool: List[dict], embedder: SentenceTransformer):
    logging.info("Embedding training pool for FAISS (in memory)...")
    if not train_pool:
        logging.info("Training pool is empty; skipping FAISS index creation.")
        return None

    train_texts = [get_retrieval_text(item) for item in train_pool]
    embeddings = embedder.encode(
        train_texts,
        batch_size=512,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    logging.info(f"Successfully indexed {index.ntotal} examples in memory.")
    return index


def find_best_matches(
    test_data: List[dict],
    train_pool: List[dict],
    index,
    embedder: SentenceTransformer,
    search_k: int = 20,
):
    logging.info(f"Retrieving top-{search_k} matches for test data...")
    if index is None or not train_pool:
        return [[] for _ in test_data]

    search_k = min(search_k, len(train_pool))
    test_texts = [get_retrieval_text(item) for item in test_data]
    test_embeddings = embedder.encode(
        test_texts,
        batch_size=512,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    _, indices = index.search(test_embeddings, search_k)

    all_matched_examples = []
    for i in range(len(test_data)):
        matches_for_this_test = [train_pool[idx] for idx in indices[i] if idx >= 0]
        all_matched_examples.append(matches_for_this_test)
    return all_matched_examples


def select_balanced_examples(
    candidates: List[dict],
    k_shot: int,
    max_per_label: int = 1,
    max_na: int = 1,
):
    """
    Keeps retrieval order, but avoids letting one label dominate.
    First pass: one per non-NA label.
    Second pass: limited NA.
    Third pass: fill remaining slots in retrieval order.
    """
    def ex_id(ex: dict):
        rm0 = safe_first_relation_mention(ex)
        return (
            ex.get("sentText", ""),
            rm0.get("em1Text", ""),
            rm0.get("em2Text", ""),
            rm0.get("label", ""),
        )

    picked = []
    seen_ids = set()
    label_counts = defaultdict(int)
    na_count = 0

    for ex in candidates:
        key = ex_id(ex)
        if key in seen_ids:
            continue
        label = get_relation_label(ex)
        if label == "NA":
            continue
        if label_counts[label] >= max_per_label:
            continue

        picked.append(ex)
        seen_ids.add(key)
        label_counts[label] += 1
        if len(picked) >= k_shot:
            return picked[:k_shot]

    for ex in candidates:
        key = ex_id(ex)
        if key in seen_ids:
            continue
        label = get_relation_label(ex)
        if label != "NA":
            continue
        if na_count >= max_na:
            continue

        picked.append(ex)
        seen_ids.add(key)
        na_count += 1
        if len(picked) >= k_shot:
            return picked[:k_shot]

    for ex in candidates:
        key = ex_id(ex)
        if key in seen_ids:
            continue
        picked.append(ex)
        seen_ids.add(key)
        if len(picked) >= k_shot:
            return picked[:k_shot]

    return picked[:k_shot]


# ==========================================
# 5. PROMPTING HELPERS
# ==========================================
def generate_prompts(
    test_data: List[dict],
    all_matched_examples: List[List[dict]],
    tokenizer,
    max_prompt_len: int = 4000,
):
    logging.info("Formatting chat prompts with strict ID-only output...")

    flat_prompts = []
    flat_metadata = []

    valid_ids = ", ".join(ID_TO_LABEL.keys())
    system_content = (
        "You are an expert cross-lingual relation extraction model.\n"
        "Use the ontology below to decide the relation.\n\n"
        f"{MAPPED_ONTOLOGY_STR}\n\n"
        "RULES:\n"
        f"1. You will be given text in any language.\n"
        f"2. Output exactly one relation ID from this set: {valid_ids}\n"
        f"3. Output only the ID. No explanation, no label text, no punctuation, no markdown.\n"
        f"4. If uncertain, choose the single best relation ID.\n"
    )

    for item_idx, (test_item, matched_examples) in enumerate(zip(test_data, all_matched_examples)):
        relation_mentions = test_item.get("relationMentions", [])
        if not isinstance(relation_mentions, list):
            continue

        for mention_idx, mention in enumerate(relation_mentions):
            if not isinstance(mention, dict):
                continue

            test_head = mention.get("em1Text", "NA")
            test_tail = mention.get("em2Text", "NA")
            current_examples = matched_examples[:]

            while True:
                examples_text = []
                for ex in current_examples:
                    rm0 = safe_first_relation_mention(ex)
                    head = rm0.get("em1Text", "NA")
                    tail = rm0.get("em2Text", "NA")
                    label = rm0.get("label", "NA")
                    label_id = LABEL_TO_ID.get(label, "R0")

                    examples_text.append(
                        f"Text: {ex.get('sentText', '')}\n"
                        f"Subject: {head}\n"
                        f"Object: {tail}\n"
                        f"Relation: {label_id}"
                    )

                task_content = (
                    f"Text: {test_item.get('sentText', '')}\n"
                    f"Subject: {test_head}\n"
                    f"Object: {test_tail}\n"
                    f"Relation:"
                )

                if current_examples:
                    few_shot_block = "\n\n".join(examples_text)
                    user_content = f"Examples:\n{few_shot_block}\n\nTask:\n{task_content}"
                else:
                    user_content = f"Task:\n{task_content}"

                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ]

                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                token_count = len(tokenizer.encode(prompt, add_special_tokens=False))

                if token_count <= max_prompt_len or len(current_examples) == 0:
                    flat_prompts.append(prompt)
                    flat_metadata.append((item_idx, mention_idx))
                    break
                else:
                    current_examples.pop()

    return flat_prompts, flat_metadata


# ==========================================
# 5.1 RETRIEVAL PREVIEW LOGGING
# ==========================================
def log_retrieved_examples(split_key: str, test_data: List[dict], matches: List[List[dict]], n_samples: int = 2, n_retrieved: int = 3):
    logging.info(f"\n--- Retrieved examples preview for {split_key} ---")
    for i, (item, exs) in enumerate(zip(test_data[:n_samples], matches[:n_samples])):
        rm0 = safe_first_relation_mention(item)
        logging.info(f"\n[{split_key}] Query {i}")
        logging.info(f"Sentence: {item.get('sentText', '')}")
        logging.info(f"Subject: {rm0.get('em1Text', '')} | Object: {rm0.get('em2Text', '')}")
        logging.info("Top retrieved:")
        for j, ex in enumerate(exs[:n_retrieved]):
            erm0 = safe_first_relation_mention(ex)
            logging.info(
                f"  {j+1}. label={erm0.get('label', 'NA')} | "
                f"Subj={erm0.get('em1Text', '')} | Obj={erm0.get('em2Text', '')} | "
                f"Text={ex.get('sentText', '')}"
            )


# ==========================================
# 6. ROBUST PREDICTION PARSING
# ==========================================
def _recursive_strings(obj: Any) -> List[str]:
    out = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.append(k)
            out.extend(_recursive_strings(v))
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_recursive_strings(x))
    return out


def _try_parse_jsonish(text: str) -> List[str]:
    candidates = []
    t = strip_code_fences(text)

    try:
        obj = json.loads(t)
        candidates.extend(_recursive_strings(obj))
        return candidates
    except Exception:
        pass

    obj_match = re.search(r"\{.*\}", t, flags=re.DOTALL)
    arr_match = re.search(r"\[.*\]", t, flags=re.DOTALL)

    for piece in [obj_match.group(0) if obj_match else None, arr_match.group(0) if arr_match else None]:
        if not piece:
            continue
        try:
            obj = json.loads(piece)
            candidates.extend(_recursive_strings(obj))
        except Exception:
            continue

    return candidates


def extract_label_from_id(
    raw_pred_text: str,
    id_to_label_map: dict,
    alias_to_label_map: Optional[dict] = None,
) -> str:
    if raw_pred_text is None:
        return "NA"

    raw = strip_code_fences(str(raw_pred_text))
    raw_norm = normalize_text(raw)

    id_patterns = [
        r"\bR\s*0*(\d{1,3})\b",
        r"\bRELATION\s*[:=]?\s*R\s*0*(\d{1,3})\b",
        r"\bANSWER\s*[:=]?\s*R\s*0*(\d{1,3})\b",
    ]
    for pat in id_patterns:
        m = re.search(pat, raw, flags=re.IGNORECASE)
        if m:
            pred_id = f"R{int(m.group(1))}"
            if pred_id in id_to_label_map:
                return id_to_label_map[pred_id]

    for candidate in _try_parse_jsonish(raw):
        c_norm = normalize_text(candidate)

        m = re.search(r"\bR\s*0*(\d{1,3})\b", candidate, flags=re.IGNORECASE)
        if m:
            pred_id = f"R{int(m.group(1))}"
            if pred_id in id_to_label_map:
                return id_to_label_map[pred_id]

        if alias_to_label_map:
            for alias, label in alias_to_label_map.items():
                if alias and alias in c_norm:
                    return label

    if alias_to_label_map:
        for alias, label in sorted(alias_to_label_map.items(), key=lambda x: len(x[0]), reverse=True):
            if not alias or label == "NA":
                continue
            if alias in raw_norm:
                return label

    for label in sorted(id_to_label_map.values(), key=len, reverse=True):
        if label == "NA":
            continue
        last_part = normalize_text(label.split("/")[-1].replace("_", " "))
        if last_part and last_part in raw_norm:
            return label

    return "NA"


# ==========================================
# 7. MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Cross-Lingual ICL with vLLM and FAISS")

    # Train Dataset Paths
    parser.add_argument("--hi_train_path", type=str, default="../sft_dataset/hi_train.jsonl")
    parser.add_argument("--kn_train_path", type=str, default="../sft_dataset/kn_train.jsonl")
    parser.add_argument("--or_train_path", type=str, default="../sft_dataset/or_train_mapped.jsonl")
    parser.add_argument("--tcy_train_path", type=str, default="../sft_dataset/tcy_train_mapped.jsonl")
    parser.add_argument("--train_data_path", type=str, default="../en_sft_dataset/train.jsonl")

    # Val Dataset Paths
    parser.add_argument("--hi_val_path", type=str, default="../sft_dataset/hi_val.jsonl")
    parser.add_argument("--kn_val_path", type=str, default="../sft_dataset/kn_val.jsonl")
    parser.add_argument("--or_val_path", type=str, default="../sft_dataset/or_val_mapped.jsonl")
    parser.add_argument("--tcy_val_path", type=str, default="../sft_dataset/tcy_val_mapped.jsonl")
    parser.add_argument("--valid_data_path", type=str, default="../en_sft_dataset/valid2.jsonl")

    # Maps
    parser.add_argument("--hi_map", type=str, default="../sft_dataset/hi_map.json")
    parser.add_argument("--kn_map", type=str, default="../sft_dataset/kn_map.json")
    parser.add_argument("--or_map", type=str, default="../sft_dataset/or_map.json")
    parser.add_argument("--tcy_map", type=str, default="../sft_dataset/tcy_map.json")

    # infer.sh compatibility
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--map_path", type=str, default=None)

    # Model & Output Config
    parser.add_argument("--output_dir", type=str, default="./task3_outputs")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--k_shot", type=int, default=10, help="Number of demonstrations to keep after balancing")
    parser.add_argument("--max_prompt_len", type=int, default=4000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    log_file = os.path.join(args.output_dir, "task3_pipeline.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    # Load embedder once and reuse it for cache building and retrieval.
    embedder = SentenceTransformer("BAAI/bge-m3")

    # ------------------------------------------------
    # PHASE 1: Build or load English-only FAISS index
    # ------------------------------------------------
    logging.info("\n--- PHASE 1: BUILDING / LOADING ENGLISH-ONLY FAISS INDEX ---")

    cache_index_path = os.path.join(args.output_dir, "english_faiss.index")
    cache_pool_path = os.path.join(args.output_dir, "english_train_pool.jsonl")

    english_train_pool = []
    english_index = None

    cache_ok = os.path.exists(cache_index_path) and os.path.exists(cache_pool_path)
    if cache_ok:
        try:
            logging.info("Found cached English FAISS index and pool. Loading from disk...")
            english_train_pool = build_dataset(cache_pool_path)
            english_index = faiss.read_index(cache_index_path)

            if english_index.ntotal != len(english_train_pool):
                logging.info("Cache size mismatch between index and pool. Rebuilding cache.")
                english_train_pool = []
                english_index = None
                cache_ok = False
            else:
                logging.info(f"Loaded cached FAISS index with {english_index.ntotal} vectors.")
        except Exception as e:
            logging.info(f"Failed to load cache, rebuilding instead. Reason: {e}")
            english_train_pool = []
            english_index = None
            cache_ok = False

    if not cache_ok:
        if os.path.exists(args.train_data_path):
            english_train_pool = build_dataset(args.train_data_path)
            english_train_pool = flatten_relation_mentions(english_train_pool)
        else:
            logging.info(f"English training file not found at {args.train_data_path}")

        english_index = create_faiss_index(english_train_pool, embedder)

        if english_index is not None:
            faiss.write_index(english_index, cache_index_path)
            save_dataset(cache_pool_path, english_train_pool)
            logging.info(f"Saved FAISS index to {cache_index_path}")
            logging.info(f"Saved English pool to {cache_pool_path}")

    eng_identity_map = {label: label for label in NYT_ONTOLOGY.keys()}
    eng_identity_map["NA"] = "NA"

    # ------------------------------------------------
    # SINGLE-FILE MODE FOR infer.sh
    # ------------------------------------------------
    if args.test_file and args.output_file:
        logging.info("\n--- SINGLE FILE INFERENCE MODE ---")

        test_data = build_dataset(args.test_file)

        if args.map_path and os.path.exists(args.map_path):
            eng_to_nat_map, nat_to_eng_map = load_maps(args.map_path)
        else:
            eng_to_nat_map, nat_to_eng_map = eng_identity_map, eng_identity_map

        candidates = find_best_matches(
            test_data=test_data,
            train_pool=english_train_pool,
            index=english_index,
            embedder=embedder,
            search_k=max(30, args.k_shot * 8),
        )

        final_matches = [
            select_balanced_examples(
                cands,
                k_shot=args.k_shot,
                max_per_label=2,
                max_na=1,
            )
            for cands in candidates
        ]

        tokenizer = AutoTokenizer.from_pretrained(args.model_name)

        llm = LLM(
            model=args.model_name,
            dtype="float16",
            max_model_len=4096,
            enable_prefix_caching=False,
            enforce_eager=True,
            gpu_memory_utilization=0.90,
        )

        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=16,
            stop=["\n", "<|eot_id|>", "</s>"],
        )

        alias_to_label_map = build_alias_to_label_map(nat_to_eng_map)

        flat_prompts, flat_metadata = generate_prompts(
            test_data,
            final_matches,
            tokenizer,
            max_prompt_len=args.max_prompt_len,
        )

        logging.info(f"Generating {len(flat_prompts)} predictions for single-file mode...")
        outputs = llm.generate(flat_prompts, sampling_params=sampling_params)

        for out, (item_idx, mention_idx) in zip(outputs, flat_metadata):
            raw_pred_text = out.outputs[0].text.strip() if out.outputs else ""
            extracted_eng_label = extract_label_from_id(
                raw_pred_text,
                ID_TO_LABEL,
                alias_to_label_map=alias_to_label_map,
            )

            native_pred_text = eng_to_nat_map.get(extracted_eng_label, "NA") if eng_to_nat_map else extracted_eng_label
            update_existing_relation_mention(
                test_data[item_idx],
                mention_idx,
                native_pred_text,
            )

        output_dir = os.path.dirname(args.output_file) or "."
        os.makedirs(output_dir, exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f_out:
            for item in test_data:
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

        logging.info(f"Saved predictions to {args.output_file}")
        return

    # ------------------------------------------------
    # OLD MULTI-LANGUAGE BEHAVIOR
    # ------------------------------------------------
    hi_eng_to_nat, hi_nat_to_eng = load_maps(args.hi_map)
    kn_eng_to_nat, kn_nat_to_eng = load_maps(args.kn_map)
    or_eng_to_nat, or_nat_to_eng = load_maps(args.or_map)
    tcy_eng_to_nat, tcy_nat_to_eng = load_maps(args.tcy_map)

    language_configs = {
        "Hindi": {
            "train_path": args.hi_train_path,
            "val_path": args.hi_val_path,
            "eng_to_nat": hi_eng_to_nat,
            "nat_to_eng": hi_nat_to_eng,
        },
        "Kannada": {
            "train_path": args.kn_train_path,
            "val_path": args.kn_val_path,
            "eng_to_nat": kn_eng_to_nat,
            "nat_to_eng": kn_nat_to_eng,
        },
        "Oriya": {
            "train_path": args.or_train_path,
            "val_path": args.or_val_path,
            "eng_to_nat": or_eng_to_nat,
            "nat_to_eng": or_nat_to_eng,
        },
        "Tulu": {
            "train_path": args.tcy_train_path,
            "val_path": args.tcy_val_path,
            "eng_to_nat": tcy_eng_to_nat,
            "nat_to_eng": tcy_nat_to_eng,
        },
        "English": {
            "train_path": None,
            "val_path": args.valid_data_path,
            "eng_to_nat": eng_identity_map,
            "nat_to_eng": eng_identity_map,
        },
    }

    all_language_data = {}
    all_language_matches = {}

    retrieval_search_k = max(30, args.k_shot * 8)

    for lang, cfg in language_configs.items():
        split_paths = []
        if cfg.get("train_path"):
            split_paths.append(("train", cfg["train_path"]))
        split_paths.append(("val", cfg["val_path"]))

        for split_name, data_path in split_paths:
            if not os.path.exists(data_path):
                logging.info(f"Skipping {lang} {split_name}: File {data_path} not found.")
                continue

            split_key = f"{lang}_{split_name}"
            test_data = build_dataset(data_path)

            candidates = find_best_matches(
                test_data=test_data,
                train_pool=english_train_pool,
                index=english_index,
                embedder=embedder,
                search_k=retrieval_search_k,
            )

            final_matches = [
                select_balanced_examples(
                    cands,
                    k_shot=args.k_shot,
                    max_per_label=2,
                    max_na=1,
                )
                for cands in candidates
            ]

            all_language_data[split_key] = test_data
            all_language_matches[split_key] = final_matches

            log_retrieved_examples(split_key, test_data, final_matches)

    # No more embedding work after this point.
    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------
    # PHASE 2: Load vLLM once and run all splits
    # ------------------------------------------------
    logging.info("\n--- PHASE 2: LOADING vLLM & GENERATING PREDICTIONS ---")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    llm = LLM(
        model=args.model_name,
        dtype="float16",
        max_model_len=4096,
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=0.90,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=16,
        stop=["\n", "<|eot_id|>", "</s>"],
    )

    def run_split(split_key: str, test_data: list, matches: list, eng_to_nat_map: dict, nat_to_eng_map: dict, gold_path: str):
        logging.info(f"\n{'=' * 40}\nProcessing {split_key}\n{'=' * 40}")

        alias_to_label_map = build_alias_to_label_map(nat_to_eng_map)

        flat_prompts, flat_metadata = generate_prompts(
            test_data,
            matches,
            tokenizer,
            max_prompt_len=args.max_prompt_len,
        )

        logging.info(f"Generating {len(flat_prompts)} predictions across {len(test_data)} sentences for {split_key}...")
        outputs = llm.generate(flat_prompts, sampling_params=sampling_params)

        for out, (item_idx, mention_idx) in zip(outputs, flat_metadata):
            raw_pred_text = out.outputs[0].text.strip() if out.outputs else ""
            extracted_eng_label = extract_label_from_id(
                raw_pred_text,
                ID_TO_LABEL,
                alias_to_label_map=alias_to_label_map,
            )

            if eng_to_nat_map:
                native_pred_text = eng_to_nat_map.get(extracted_eng_label, "NA")
            else:
                native_pred_text = extracted_eng_label

            update_existing_relation_mention(
                test_data[item_idx],
                mention_idx,
                native_pred_text,
            )

        pred_filepath = os.path.join(args.output_dir, f"task3_predictions_{split_key.lower()}.jsonl")

        with open(pred_filepath, "w", encoding="utf-8") as f_pred:
            for item in test_data:
                f_pred.write(json.dumps(item, ensure_ascii=False) + "\n")

        logging.info(f"Saved {split_key} predictions to {pred_filepath}")

        logging.info(f"\n--- Calling eval.py for {split_key} ---")
        result = subprocess.run(
            ["python", "../eval.py", pred_filepath, gold_path],
            capture_output=True,
            text=True,
        )

        if result.stdout.strip():
            logging.info("\n" + result.stdout.strip())

        if result.returncode != 0:
            logging.error(f"eval.py exited with code {result.returncode}")

        if result.stderr.strip():
            logging.error("\n" + result.stderr.strip())

    for split_key, test_data in all_language_data.items():
        lang, split_name = split_key.rsplit("_", 1)
        cfg = language_configs[lang]
        matches = all_language_matches[split_key]
        gold_path = cfg["train_path"] if split_name == "train" else cfg["val_path"]

        run_split(
            split_key=split_key,
            test_data=test_data,
            matches=matches,
            eng_to_nat_map=cfg["eng_to_nat"],
            nat_to_eng_map=cfg["nat_to_eng"],
            gold_path=gold_path,
        )


if __name__ == "__main__":
    main()
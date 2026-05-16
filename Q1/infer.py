import argparse
import json
import os
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, AutoConfig
from peft import PeftModel, PeftConfig

def get_smart_truncated_ids(sent, head, tail, tokenizer, max_length):
    # Aligned exactly with the replacement logic in REDataset
    marked_text = sent
    if head:
        marked_text = marked_text.replace(head, f" [SUBJ] {head} [/SUBJ] ", 1)
    if tail:
        marked_text = marked_text.replace(tail, f" [OBJ] {tail} [/OBJ] ", 1)

    prefix = "Determine the specific relation from the subject [SUBJ] to the object [OBJ].\n\nSentence: "
    suffix = f"\nSubject: {head}\nObject: {tail}\nRelation:"

    prefix_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]

    budget = max_length - len(prefix_ids) - len(suffix_ids)
    text_ids = tokenizer(marked_text, add_special_tokens=False)["input_ids"]

    if len(text_ids) > budget:
        text_ids = text_ids[:budget]

    return prefix_ids + text_ids + suffix_ids

def main():
    parser = argparse.ArgumentParser(description="Inference for Classification RE Model")
    parser.add_argument("--base_model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model_dir", type=str, default="./outputs", help="Directory with RE LoRA and head")
    parser.add_argument("--cpt_adapter_path", type=str, default=None, help="Path to the pre-trained language CPT adapter") 
    parser.add_argument("--test_data_path", type=str, required=True, help="Input .jsonl")
    parser.add_argument("--output_path", type=str, required=True, help="Output .jsonl")
    parser.add_argument("--label_path", type=str, default="../labels2idx.json")
    parser.add_argument("--map_path", type=str, default=None, help="English to Native mapping file")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.label_path, 'r', encoding='utf-8') as f:
        label2idx = json.load(f)
    idx2label = {v: k for k, v in label2idx.items()}
    
    eng_to_native_map = {}
    if args.map_path and os.path.exists(args.map_path):
        with open(args.map_path, 'r', encoding='utf-8') as f:
            eng_to_native_map = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model and adapters...")
    config = AutoConfig.from_pretrained(args.base_model_name)
    base_model = AutoModel.from_pretrained(args.base_model_name, torch_dtype=torch.float16)

    # Safely handle the CPT adapter if provided and exists
    if args.cpt_adapter_path and os.path.exists(args.cpt_adapter_path):
        print(f"Merging language CPT adapter from {args.cpt_adapter_path}...")
        cpt_peft_config = PeftConfig.from_pretrained(args.cpt_adapter_path)
        cpt_peft_config.task_type = "FEATURE_EXTRACTION"
        cpt_model = PeftModel.from_pretrained(base_model, args.cpt_adapter_path, config=cpt_peft_config)
        base_model = cpt_model.merge_and_unload()
        
        if hasattr(base_model, "peft_config"):
            delattr(base_model, "peft_config")
    else:
        print("No CPT adapter provided or path invalid. Using vanilla base model.")

    print(f"Loading RE adapter from {args.model_dir}...")
    peft_config = PeftConfig.from_pretrained(args.model_dir)
    peft_config.task_type = "FEATURE_EXTRACTION" 
    
    backbone = PeftModel.from_pretrained(base_model, args.model_dir, config=peft_config)
    backbone.to(device).eval()

    head = nn.Linear(config.hidden_size, len(label2idx))
    head_path = os.path.join(args.model_dir, "classification_head.pt")
    head.load_state_dict(torch.load(head_path, map_location=device))
    head.to(device).eval()

    raw_data = []
    with open(args.test_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            raw_data.append(json.loads(line.strip()))

    requests = []
    for l_idx, obj in enumerate(raw_data):
        for m_idx, mention in enumerate(obj.get("relationMentions", [])):
            requests.append({
                "l_idx": l_idx,
                "m_idx": m_idx,
                "input_ids": get_smart_truncated_ids(
                    obj.get("sentText", ""), 
                    mention.get("em1Text", ""), 
                    mention.get("em2Text", ""), 
                    tokenizer, 
                    args.max_length
                )
            })

    print(f"Running inference on {len(requests)} mentions...")
    for i in tqdm(range(0, len(requests), args.batch_size)):
        batch = requests[i : i + args.batch_size]
        
        # Manual Right Padding for Classification Batch
        max_len = max(len(r["input_ids"]) for r in batch)
        padded_ids = []
        attn_masks = []
        
        for r in batch:
            pad_len = max_len - len(r["input_ids"])
            padded_ids.append(r["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attn_masks.append([1] * len(r["input_ids"]) + [0] * pad_len)

        inputs = {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long).to(device),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long).to(device)
        }

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            outputs = backbone(**inputs)
            hidden_states = outputs.last_hidden_state
            last_indices = (inputs["attention_mask"].sum(dim=1) - 1).clamp(min=0)
            x_last = hidden_states[torch.arange(len(batch), device=device), last_indices]
            logits = head(x_last.float())
            preds = logits.argmax(dim=-1).cpu().numpy()

        for j, pred_idx in enumerate(preds):
            req = batch[j]
            english_label = idx2label[pred_idx]
            native_label = eng_to_native_map.get(english_label, english_label)
            raw_data[req["l_idx"]]["relationMentions"][req["m_idx"]]["label"] = native_label

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        for obj in raw_data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
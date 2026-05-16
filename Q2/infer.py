import json
import re
import os
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--map_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512) 
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load mapping dictionary (English -> Native, used directly for output translation)
    eng_to_native = {}
    if args.map_path and os.path.exists(args.map_path):
        with open(args.map_path, 'r', encoding='utf-8') as f:
            eng_to_native = json.load(f)

    # 2. Load Model & Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    tokenizer.padding_side = "left" 
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_name, 
        torch_dtype=torch.float16
    )
    model = PeftModel.from_pretrained(base_model, args.model_dir)
    model.to(device).eval()

    # 3. Process Evaluation File
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    
    records = []
    prompts_ids = []  # Store tokenized inputs instead of raw text
    prompt_to_record_map = [] 
    truncated_samples = 0

    with open(args.test_file, 'r', encoding='utf-8') as f_in:
        for line in f_in:
            line = line.strip()
            if not line: continue
            record = json.loads(line)
            
            text = record.get("sentText", "")
            
            if "head" in record and "tail" in record:
                mentions = record.get("relationMentions", [])
                if not mentions:
                    mentions = [{"em1Text": record["head"], "em2Text": record["tail"], "label": "NA"}]
                else:
                    for m in mentions:
                        if "em1Text" not in m: m["em1Text"] = record["head"]
                        if "em2Text" not in m: m["em2Text"] = record["tail"]
                        if "label" not in m: m["label"] = "NA"
                record["relationMentions"] = mentions 
            else:
                mentions = record.get("relationMentions", [])
                if not mentions:
                    record["relationMentions"] = []
                    
            records.append(record)

            # Smart Truncation Logic (Per Mention)
            for m_idx, m in enumerate(record.get("relationMentions", [])):
                head = m.get("em1Text", "")
                tail = m.get("em2Text", "")
                
                prefix = "Text: "
                suffix = f"\nSubject: {head}\nObject: {tail}\nRelation:\n"
                
                prefix_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
                suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
                
                # <-- CHANGED: Use args.max_length instead of hardcoded 512 -->
                budget = args.max_length - len(prefix_ids) - len(suffix_ids)
                text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                
                if len(text_ids) > budget:
                    text_ids = text_ids[:budget]
                    truncated_samples += 1
                
                # Stitch together
                input_ids = prefix_ids + text_ids + suffix_ids
                
                prompts_ids.append(input_ids)
                prompt_to_record_map.append((len(records)-1, m_idx))

    total_samples = 0
    failed_parses = 0

    # Inference Loop
    for i in tqdm(range(0, len(prompts_ids), args.batch_size), desc="Inferencing"):
        batch_ids = prompts_ids[i : i + args.batch_size]
        mapping = prompt_to_record_map[i : i + args.batch_size]
        
        # Manual Left Padding for the Batch
        max_len = max(len(ids) for ids in batch_ids)
        
        padded_input_ids = []
        attention_masks = []
        
        for ids in batch_ids:
            pad_len = max_len - len(ids)
            padded_input_ids.append([tokenizer.pad_token_id] * pad_len + ids)
            attention_masks.append([0] * pad_len + [1] * len(ids))
            
        input_tensor = torch.tensor(padded_input_ids, dtype=torch.long).to(device)
        mask_tensor = torch.tensor(attention_masks, dtype=torch.long).to(device)
        
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model.generate(
                input_ids=input_tensor,
                attention_mask=mask_tensor,
                max_new_tokens=30,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
        for j, out_tokens in enumerate(outputs):
            rec_idx, m_idx = mapping[j]
            # Since we manually padded to input_tensor.shape[1], generated tokens start exactly there
            input_len = input_tensor.shape[1] 
            gen_text = tokenizer.decode(out_tokens[input_len:], skip_special_tokens=True)
            
            total_samples += 1
            
            match = re.search(r'"label":\s*"([^"]+)"', gen_text)
            if match:
                pred_raw = match.group(1).strip()
            else:
                pred_raw = "NA"
                failed_parses += 1
            
            pred_final = eng_to_native.get(pred_raw, pred_raw)
            
            records[rec_idx]["relationMentions"][m_idx]["label"] = pred_final
            
    with open(args.output_file, 'w', encoding='utf-8') as f_out:
        for rec in records:
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n--- Inference Stats for {os.path.basename(args.test_file)} ---")
    print(f"Total Mentions Evaluated: {total_samples}")
    print(f"Truncated Prompts:        {truncated_samples}")
    print(f"Failed JSON Parses:       {failed_parses}")
    if total_samples > 0:
        success_rate = ((total_samples - failed_parses) / total_samples) * 100
        print(f"Parse Success Rate:       {success_rate:.2f}%")
    print("-" * 40 + "\n")

if __name__ == "__main__":
    main()
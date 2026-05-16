import json
import os
import torch
from torch.utils.data import Dataset

class REDataset(Dataset):
    def __init__(self, file_path, tokenizer, label2idx=None, max_length=512, label_map=None):
        self.data = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2idx = label2idx or {}
        self.label_map = label_map
        
        self.truncated_count = 0 

        if not os.path.exists(file_path):
            return

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    continue

                sent = x.get("sentText", "")
                
                if "head" in x and "tail" in x:
                    mentions = x.get("relationMentions", [])
                    if not mentions:
                        mentions = [{"em1Text": x["head"], "em2Text": x["tail"], "label": "NA"}]
                    else:
                        for m in mentions:
                            if "em1Text" not in m: m["em1Text"] = x["head"]
                            if "em2Text" not in m: m["em2Text"] = x["tail"]
                            if "label" not in m: m["label"] = "NA"
                else:
                    mentions = x.get("relationMentions", [])

                for y in mentions:
                    raw_label = y.get("label", "NA")
                    
                    if self.label_map and raw_label in self.label_map:
                        mapped_label = self.label_map[raw_label]
                    else:
                        mapped_label = raw_label

                    self.data.append({
                        "sentText": sent,
                        "head": y.get("em1Text", ""),
                        "tail": y.get("em2Text", ""), 
                        "label": mapped_label, 
                        "raw_label": raw_label 
                    })

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        text  = x["sentText"]
        head  = x["head"]
        tail  = x["tail"]
        label = x["label"] 

        # 1. Define the structural pieces
        prompt_prefix = "Text: "
        prompt_suffix = f"\nSubject: {head}\nObject: {tail}\nRelation:\n"
        pred = f'{{"label": "{label}"}}' + self.tokenizer.eos_token

        # 2. Tokenize pieces separately 
        # (add_special_tokens=True only for the first piece so BOS token is included if the model uses one)
        prefix_ids = self.tokenizer(prompt_prefix, add_special_tokens=True)["input_ids"]
        suffix_ids = self.tokenizer(prompt_suffix, add_special_tokens=False)["input_ids"]
        pred_ids = self.tokenizer(pred, add_special_tokens=False)["input_ids"]

        # 3. Calculate budget strictly for the context text
        budget = self.max_length - len(prefix_ids) - len(suffix_ids) - len(pred_ids)
        
        # Tokenize the actual sentence text
        text_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]

        # 4. Smart Truncation: Only chop the sentence text, keep formatting intact
        if len(text_ids) > budget:
            text_ids = text_ids[:budget]
            self.truncated_count += 1  # Increment our counter

        # 5. Stitch everything back together
        input_ids = prefix_ids + text_ids + suffix_ids + pred_ids
        attention_mask = [1] * len(input_ids)
        
        # 6. Mask out the prompt so loss is only calculated on the generated JSON
        prompt_length = len(prefix_ids) + len(text_ids) + len(suffix_ids)
        labels = [-100] * prompt_length + pred_ids

        return {
            "input_ids": input_ids,      
            "attention_mask": attention_mask,  
            "labels": labels,
            "class_label": self.label2idx.get(label, 0),
            "english_label": label, 
            "raw_label": x["raw_label"]
        }
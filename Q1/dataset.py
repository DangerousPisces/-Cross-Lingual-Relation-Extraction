import json
from torch.utils.data import Dataset

class REDataset(Dataset):
    def __init__(self, file_path, tokenizer, label2idx, max_length=512, label_map=None):
        self.data = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2idx = label2idx
        self.label_map = label_map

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
                for y in x.get("relationMentions", []):
                    label = y.get("label", "NA")
                    if self.label_map:
                        label = self.label_map.get(label, label)

                    head = y.get("em1Text", "")
                    tail = y.get("em2Text", "")

                    # Storing raw strings for on-the-fly tokenization
                    self.data.append({
                        "sentText": sent,
                        "head": head,
                        "tail": tail,
                        "label": label
                    })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        text = x["sentText"]
        head = x["head"]
        tail = x["tail"]
        label = x["label"]

        marked_text = text
        if head:
            marked_text = marked_text.replace(head, f" [SUBJ] {head} [/SUBJ] ", 1)
        if tail:
            marked_text = marked_text.replace(tail, f" [OBJ] {tail} [/OBJ] ", 1)

        # Smart Truncation: Isolate Prefix, Text, and Suffix
        prefix = "Determine the specific relation from the subject [SUBJ] to the object [OBJ].\n\nSentence: "
        suffix = f"\nSubject: {head}\nObject: {tail}\nRelation:"

        prefix_ids = self.tokenizer(prefix, add_special_tokens=True)["input_ids"]
        suffix_ids = self.tokenizer(suffix, add_special_tokens=False)["input_ids"]

        budget = self.max_length - len(prefix_ids) - len(suffix_ids)
        text_ids = self.tokenizer(marked_text, add_special_tokens=False)["input_ids"]

        # Only truncate the sentence text to fit the budget
        if len(text_ids) > budget:
            text_ids = text_ids[:budget]

        # Stitch together
        input_ids = prefix_ids + text_ids + suffix_ids
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": self.label2idx.get(label, 0)
        }
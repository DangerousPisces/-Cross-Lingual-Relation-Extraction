import argparse  # vsky031, scai03
import json
import os
import math
import torch
import logging
import subprocess
import time # --- ADDED: TIME LIMIT ---
from functools import partial
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoConfig, get_linear_schedule_with_warmup

from dataset import REDataset
from model import REModel

# --- ADDED: TIME LIMIT ---
GLOBAL_START_TIME = time.time()
TIME_LIMIT_SECONDS = (2 * 3600) + (50 * 60) # 2 hours 50 minutes in seconds
# -------------------------

BATCH_SIZE = 16
ACCUM_STEPS = 4
LR = 1e-4
EPOCHS = 5
WEIGHT_DECAY = 0.01
# MAX_EN_SAMPLES = 100000 # Commented out to use the entire English dataset

def train(model, train_loader, optimizer, scheduler, scaler, device):
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)
    
    for i, batch in enumerate(tqdm(train_loader, desc="Training")):
        # --- ADDED: TIME LIMIT ---
        # Checks time every batch. If time is up, breaks the batch loop so it can save the epoch.
        if time.time() - GLOBAL_START_TIME > TIME_LIMIT_SECONDS:
            logging.warning("Time limit of 2h 50m reached! Breaking batch loop to save current progress.")
            break
        # -------------------------

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        if "lang_weights" in batch:
            lang_weights = batch["lang_weights"].to(device)
        else:
            lang_weights = torch.ones_like(labels, dtype=torch.float16, device=device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            loss_vec, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = (loss_vec * lang_weights).sum() / lang_weights.sum()
            loss2 = loss / ACCUM_STEPS

        scaler.scale(loss2).backward()

        if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()

            if scale_after >= scale_before:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

    # --- MODIFIED SLIGHTLY FOR TIME LIMIT ---
    # Use (i + 1) instead of len(train_loader) so the logged loss is accurate even if stopped early
    steps_taken = (i + 1) if 'i' in locals() else 1
    return total_loss / steps_taken

def custom_collate(batch, tokenizer):
    input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
    attention_mask = [torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch]
    
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    padded_attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=0
    )

    res = {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask,
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long)
    }
    
    if "lang_weight" in batch[0]:
        res["lang_weights"] = torch.tensor([item["lang_weight"] for item in batch], dtype=torch.float32)

    return res

class WeightedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, lang_multiplier, class_weights):
        self.dataset = dataset
        self.lang_multiplier = lang_multiplier
        self.class_weights = class_weights

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx].copy()
        label_id = item["label"]
        c_weight = self.class_weights.get(label_id, 1.0)
        item["lang_weight"] = float(self.lang_multiplier * c_weight)
        return item

def compute_lang_class_weights(dataset, num_classes):
    counts = {i: 0 for i in range(num_classes)}
    if hasattr(dataset, 'data'):
        for item in dataset.data:
            lbl = item.get("label", 0)
            # Support both string labels (needing mapping) and integer labels
            if isinstance(lbl, str) and hasattr(dataset, 'label2idx'):
                label_id = dataset.label2idx.get(lbl, 0)
            else:
                label_id = int(lbl)
            counts[label_id] += 1
            
    weights = {}
    for i in range(num_classes):
        c = counts.get(i, 0)
        weights[i] = 1.0 / (c + 1)
        
    # Calculate normalization constant only from classes that actually exist in this subset
    present_weights = [weights[i] for i in range(num_classes) if counts[i] > 0]
    max_w = max(present_weights) if present_weights else 1.0
    
    return {k: v / max_w for k, v in weights.items()}

def main():
    parser = argparse.ArgumentParser(description="Train Cross-Lingual Relation Extraction Model")
    parser.add_argument("--label_path", type=str, default="../labels2idx.json")
    parser.add_argument("--train_data_path", type=str, default="../en_sft_dataset/train.jsonl")
    parser.add_argument("--valid_data_path", type=str, default="../en_sft_dataset/valid.jsonl")
    
    parser.add_argument("--hi_map_path", type=str, default="../sft_dataset/hi_map.json")
    parser.add_argument("--kn_map_path", type=str, default="../sft_dataset/kn_map.json")
    
    # Train files
    parser.add_argument("--hi_train_path", type=str, default="../sft_dataset/hi_train.jsonl")
    parser.add_argument("--kn_train_path", type=str, default="../sft_dataset/kn_train.jsonl")
    
    # Val files
    parser.add_argument("--hi_val_path", type=str, default="../sft_dataset/hi_val.jsonl")
    parser.add_argument("--kn_val_path", type=str, default="../sft_dataset/kn_val.jsonl")
    
    parser.add_argument("--output_dir", type=str, default="./outputs3")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--cpt_adapter_path", type=str, default=None, help="Path to pre-trained language CPT adapter")
    
    # Added argument for head learning rate multiplier
    parser.add_argument("--head_lr_multiplier", type=float, default=2.0, help="Multiplier for the classification head learning rate")
    
    # Only run infer + eval when this flag is passed
    parser.add_argument("--eval_mode", action="store_true", help="Run inference and evaluation after each epoch")
    
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "training2.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )

    logging.info(f"Starting training with arguments: {args}")

    # --- Setup Mappings & Dictionaries ---
    with open(args.label_path, 'r', encoding='utf-8') as f:
        label2idx = json.load(f)
    num_classes = len(label2idx)

    hi_map, kn_map = {}, {}
    if os.path.exists(args.hi_map_path):
        with open(args.hi_map_path, 'r', encoding='utf-8') as f:
            hi_map = {v: k for k, v in json.load(f).items()}
    if os.path.exists(args.kn_map_path):
        with open(args.kn_map_path, 'r', encoding='utf-8') as f:
            kn_map = {v: k for k, v in json.load(f).items()}

    # --- Group validation files for the evaluation loop ---
    # Only adds them if they exist, skipping validation if path is invalid/missing
    val_files = {}
    if os.path.exists(args.valid_data_path): val_files["English"] = args.valid_data_path
    if os.path.exists(args.hi_val_path): val_files["Hindi"] = args.hi_val_path
    if os.path.exists(args.kn_val_path): val_files["Kannada"] = args.kn_val_path

    config = AutoConfig.from_pretrained(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Load Training Datasets ---
    en_dataset = REDataset(file_path=args.train_data_path, tokenizer=tokenizer, label2idx=label2idx, max_length=512)
    
    hi_train, kn_train = [], []
    if os.path.exists(args.hi_train_path):
        hi_train = REDataset(file_path=args.hi_train_path, tokenizer=tokenizer, label2idx=label2idx, max_length=512, label_map=hi_map)
        
    if os.path.exists(args.kn_train_path):
        kn_train = REDataset(file_path=args.kn_train_path, tokenizer=tokenizer, label2idx=label2idx, max_length=512, label_map=kn_map)

    en_class_w = compute_lang_class_weights(en_dataset, num_classes)
    hi_class_w = compute_lang_class_weights(hi_train, num_classes) if len(hi_train) > 0 else {}
    kn_class_w = compute_lang_class_weights(kn_train, num_classes) if len(kn_train) > 0 else {}

    # --- ADDED LOGGING FOR FINAL WEIGHTS ---
    logging.info("\n--- FINAL CLASS WEIGHTS PER LANGUAGE ---")
    lang_configs = [
        ("English", en_class_w, 0.5), 
        ("Hindi", hi_class_w, 1.0), 
        ("Kannada", kn_class_w, 1.0)
    ]
    for lang_name, c_weights, multiplier in lang_configs:
        if c_weights:
            logging.info(f"{lang_name} (Multiplier: {multiplier}):")
            for c_id in sorted(c_weights.keys()):
                final_weight = c_weights[c_id] * multiplier
                logging.info(f"  Class {c_id}: {final_weight:.4f}")
    # ---------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize REModel with the CPT Adapter Path
    model = REModel(
        model_name=args.model_name, 
        hidden_dim=config.hidden_size, 
        num_labels=num_classes, 
        class_weights=None,
        cpt_adapter_path=args.cpt_adapter_path
    )
    model.to(device)

    logging.info("\n--- DATASET DIAGNOSTICS ---")
    logging.info(f"English Train: {len(en_dataset)} samples")
    logging.info(f"Hindi Train:   {len(hi_train)} samples")
    logging.info(f"Kannada Train: {len(kn_train)} samples")

    actual_en_size = len(en_dataset)
    target_minority_size = 400
    logging.info(f"Using ALL {actual_en_size} English samples per epoch.")
    logging.info(f"Oversampling minority languages to {target_minority_size} samples per epoch.")

    collate_fn = partial(custom_collate, tokenizer=tokenizer)
    
    # --- ADDED: Parameter grouping for distinct learning rates ---
    head_params = [p for n, p in model.named_parameters() if "head" in n and p.requires_grad]
    base_params = [p for n, p in model.named_parameters() if "head" not in n and p.requires_grad]
    
    optimizer_grouped_parameters = [
        {"params": base_params, "lr": LR},
        {"params": head_params, "lr": LR * args.head_lr_multiplier}
    ]
    
    optimizer = AdamW(optimizer_grouped_parameters, weight_decay=WEIGHT_DECAY)
    # -------------------------------------------------------------

    expected_dataset_size = actual_en_size + \
                            (target_minority_size if len(hi_train) > 0 else 0) + \
                            (target_minority_size if len(kn_train) > 0 else 0)
                            
    expected_loader_len = math.ceil(expected_dataset_size / BATCH_SIZE)
    total_steps = math.ceil(expected_loader_len / ACCUM_STEPS) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(EPOCHS):
        # --- ADDED: TIME LIMIT ---
        # Stop starting new epochs if time is already up
        if time.time() - GLOBAL_START_TIME > TIME_LIMIT_SECONDS:
            logging.warning("Time limit of 2h 50m reached! Ending training loop entirely.")
            break
        # -------------------------

        datasets_to_concat = []

        # No subsetting for English, just use the entire dataset directly
        datasets_to_concat.append(WeightedDataset(en_dataset, lang_multiplier=1.0, class_weights=en_class_w))
        
        if len(hi_train) > 0:
            hi_indices = torch.randint(0, len(hi_train), (target_minority_size,)).tolist()
            datasets_to_concat.append(WeightedDataset(Subset(hi_train, hi_indices), lang_multiplier=1.0, class_weights=hi_class_w))
            
        if len(kn_train) > 0:
            kn_indices = torch.randint(0, len(kn_train), (target_minority_size,)).tolist()
            datasets_to_concat.append(WeightedDataset(Subset(kn_train, kn_indices), lang_multiplier=1.0, class_weights=kn_class_w))

        combined_train_dataset = ConcatDataset(datasets_to_concat)
        train_loader = DataLoader(
            combined_train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
            collate_fn=collate_fn, num_workers=1, pin_memory=True
        )

        train_loss = train(model, train_loader, optimizer, scheduler, scaler, device)
        logging.info(f"\n=== Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} ===")
        
        # 1. Save checkpoint for infer.py to consume
        ckpt_dir = os.path.join(args.output_dir, f"epoch_{epoch+1}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model.backbone.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        torch.save(model.head.state_dict(), os.path.join(ckpt_dir, "classification_head.pt"))

        # 2. Offload model from GPU to avoid Out-Of-Memory when infer.py runs
        model.to('cpu')
        torch.cuda.empty_cache()

        # 3. Run Inference and Eval Scripts only in eval_mode
        if args.eval_mode:
            for lang, ref_path in val_files.items():
                pred_path = os.path.join(ckpt_dir, f"preds_{lang.lower()}.jsonl")
                
                # Formulate infer.py command
                infer_cmd = [
                    "python", "infer.py",
                    "--base_model_name", args.model_name,
                    "--model_dir", ckpt_dir,
                    "--test_data_path", ref_path,
                    "--output_path", pred_path,
                    "--label_path", args.label_path
                ]
                if args.cpt_adapter_path:
                    infer_cmd.extend(["--cpt_adapter_path", args.cpt_adapter_path])

                if lang == "Hindi" and os.path.exists(args.hi_map_path):
                    infer_cmd.extend(["--map_path", args.hi_map_path])
                elif lang == "Kannada" and os.path.exists(args.kn_map_path):
                    infer_cmd.extend(["--map_path", args.kn_map_path])

                logging.info(f"[{lang}] Running infer.py on {ref_path}...")
                subprocess.run(infer_cmd, check=True)

                # Formulate eval.py command (one level up via absolute path)
                eval_script = os.path.abspath("../eval.py")
                eval_cmd = ["python", eval_script, pred_path, ref_path]
                
                logging.info(f"[{lang}] Running {eval_script}...")
                result = subprocess.run(eval_cmd, capture_output=True, text=True)
                
                logging.info(f"\n--- {lang} Validation Results (Epoch {epoch+1}) ---")
                logging.info("\n" + result.stdout.strip())
                if result.stderr:
                    logging.error("\n" + result.stderr.strip())

        # 4. Bring model back to GPU for the next training epoch
        model.to(device)

if __name__ == "__main__":
    main()
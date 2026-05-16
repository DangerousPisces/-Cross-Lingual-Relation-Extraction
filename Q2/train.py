import argparse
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
TIME_LIMIT_SECONDS = (4 * 3600) + (50 * 60) # 4 hours 50 minutes in seconds
# -------------------------

BATCH_SIZE = 8
ACCUM_STEPS = 8
LR = 2e-4
EPOCHS = 5
WEIGHT_DECAY = 0.01
# MAX_EN_SAMPLES = 100000 # Commented out to use the entire English dataset

def train(model, train_loader, optimizer, scheduler, scaler, device):
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)

    for i, batch in enumerate(tqdm(train_loader, desc="Training", dynamic_ncols=True)):
        # --- ADDED: TIME LIMIT ---
        # Checks time every batch. If time is up, breaks the batch loop to save current progress.
        if time.time() - GLOBAL_START_TIME > TIME_LIMIT_SECONDS:
            logging.warning("Time limit of 4h 50m reached! Breaking batch loop to save current progress.")
            break
        # -------------------------

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            hf_loss, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = hf_loss / ACCUM_STEPS

        scaler.scale(loss).backward()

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

        # Scale back up for accurate logging
        total_loss += loss.item() * ACCUM_STEPS

    # --- MODIFIED SLIGHTLY FOR TIME LIMIT ---
    # Use (i + 1) instead of len(train_loader) so the logged loss is accurate even if stopped early
    steps_taken = (i + 1) if 'i' in locals() else 1
    return total_loss / steps_taken


def custom_collate(batch, tokenizer):
    input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
    attention_mask = [torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch]
    labels = [torch.tensor(item["labels"], dtype=torch.long) for item in batch]

    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    padded_attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=0
    )
    padded_labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=-100
    )

    res = {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask,
        "labels": padded_labels,
    }

    return res


def get_class_balanced_indices(dataset, target_size, max_oversample=5.0):
    if len(dataset) == 0 or target_size == 0:
        return []

    # 1. Count class frequencies
    counts = {}
    labels = []
    for item in dataset.data:
        lbl_str = item.get("label", "")
        lbl_id = dataset.label2idx.get(lbl_str, 0)
        labels.append(lbl_id)
        counts[lbl_id] = counts.get(lbl_id, 0) + 1

    if not counts:
        return torch.randint(0, len(dataset), (target_size,)).tolist()

    max_freq = max(counts.values())

    # 2. Calculate drawing weights (capped at max_oversample)
    class_weights = {}
    for c, count in counts.items():
        class_weights[c] = min(float(max_freq) / count, max_oversample)

    # 3. Assign weight to every sample in the dataset
    sample_weights = torch.tensor([class_weights[l] for l in labels], dtype=torch.float)

    # 4. Sample the indices probabilistically with replacement
    indices = torch.multinomial(sample_weights, target_size, replacement=True).tolist()
    return indices


def load_and_reverse_map(path):
    if path and os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            raw_map = json.load(f)
            return {v: k for k, v in raw_map.items()}
    return None


def main():
    parser = argparse.ArgumentParser(description="Train Cross-Lingual Generative RE Model")
    parser.add_argument("--label_path", type=str, default="../labels2idx.json")
    parser.add_argument("--train_data_path", type=str, default="../en_sft_dataset/train.jsonl")
    parser.add_argument("--valid_data_path", type=str, default="../en_sft_dataset/valid.jsonl")

    parser.add_argument("--hi_train_path", type=str, default="../sft_dataset/hi_train.jsonl")
    parser.add_argument("--kn_train_path", type=str, default="../sft_dataset/kn_train.jsonl")
    parser.add_argument("--or_train_path", type=str, default="../sft_dataset/or_train.jsonl")
    parser.add_argument("--tcy_train_path", type=str, default="../sft_dataset/tcy_val.jsonl")

    parser.add_argument("--hi_val_path", type=str, default="../sft_dataset/hi_val.jsonl")
    parser.add_argument("--kn_val_path", type=str, default="../sft_dataset/kn_val.jsonl")
    parser.add_argument("--or_val_path", type=str, default="../sft_dataset/or_val.jsonl")
    parser.add_argument("--tcy_val_path", type=str, default="../sft_dataset/tcy_val.jsonl")

    parser.add_argument("--hi_map_path", type=str, default="../sft_dataset/hi_map.json")
    parser.add_argument("--kn_map_path", type=str, default="../sft_dataset/kn_map.json")
    parser.add_argument("--or_map_path", type=str, default="../sft_dataset/or_map.json")
    parser.add_argument("--tcy_map_path", type=str, default="../sft_dataset/tcy_map.json")

    parser.add_argument("--output_dir", type=str, default="./outputs2")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--eval_mode", action="store_true", help="Run inference and evaluation after each epoch")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )

    with open(args.label_path, 'r', encoding='utf-8') as f:
        label2idx = json.load(f)

    hi_map = load_and_reverse_map(args.hi_map_path)
    kn_map = load_and_reverse_map(args.kn_map_path)
    or_map = load_and_reverse_map(args.or_map_path)
    tcy_map = load_and_reverse_map(args.tcy_map_path)

    # Skip if valid files aren't found
    val_files = {"English": args.valid_data_path}
    if os.path.exists(args.hi_val_path):
        val_files["Hindi"] = args.hi_val_path
    if os.path.exists(args.kn_val_path):
        val_files["Kannada"] = args.kn_val_path
    if os.path.exists(args.or_val_path):
        val_files["Odia"] = args.or_val_path
    if os.path.exists(args.tcy_val_path):
        val_files["Tulu"] = args.tcy_val_path

    config = AutoConfig.from_pretrained(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    en_dataset = REDataset(args.train_data_path, tokenizer, label2idx, max_length=512)
    hi_train = REDataset(args.hi_train_path, tokenizer, label2idx, max_length=512, label_map=hi_map)
    kn_train = REDataset(args.kn_train_path, tokenizer, label2idx, max_length=512, label_map=kn_map)
    or_train = REDataset(args.or_train_path, tokenizer, label2idx, max_length=512, label_map=or_map)
    tcy_train = REDataset(args.tcy_train_path, tokenizer, label2idx, max_length=512, label_map=tcy_map)

    logging.info("\n" + "=" * 50)
    logging.info("DATASET SIZES BEFORE UPSAMPLING:")
    logging.info(f"  English: {len(en_dataset)} samples")
    logging.info(f"  Hindi:   {len(hi_train)} samples")
    logging.info(f"  Kannada: {len(kn_train)} samples")
    logging.info(f"  Odia:    {len(or_train)} samples")
    logging.info(f"  Tulu:    {len(tcy_train)} samples")
    logging.info("=" * 50 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = REModel(args.model_name, hidden_dim=config.hidden_size, num_labels=len(label2idx))
    model.to(device)

    actual_en_size = len(en_dataset)

    collate_fn = partial(custom_collate, tokenizer=tokenizer)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Calculate exact steps assuming English + (5x all Indic languages)
    expected_dataset_size = actual_en_size
    for split in [hi_train, kn_train, or_train, tcy_train]:
        if len(split) > 0:
            expected_dataset_size += (len(split) * 5)

    expected_loader_len = math.ceil(expected_dataset_size / BATCH_SIZE)
    total_steps = math.ceil(expected_loader_len / ACCUM_STEPS) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(EPOCHS):
        # --- ADDED: TIME LIMIT ---
        # Stop starting new epochs if time is already up
        if time.time() - GLOBAL_START_TIME > TIME_LIMIT_SECONDS:
            logging.warning("Time limit of 4h 50m reached! Ending training loop entirely.")
            break
        # -------------------------

        datasets_to_concat = []

        if len(en_dataset) > 0:
            en_indices = get_class_balanced_indices(en_dataset, actual_en_size, max_oversample=5.0)
            datasets_to_concat.append(Subset(en_dataset, en_indices))

        for train_split in [hi_train, kn_train, or_train, tcy_train]:
            if len(train_split) > 0:
                target_size = len(train_split) * 5
                indices = get_class_balanced_indices(train_split, target_size, max_oversample=5.0)
                datasets_to_concat.append(Subset(train_split, indices))

        combined_train_dataset = ConcatDataset(datasets_to_concat)
        train_loader = DataLoader(
            combined_train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True
        )

        train_loss = train(model, train_loader, optimizer, scheduler, scaler, device)
        logging.info(f"\n=== Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss:.4f} ===")

        # Keep this if your dataset exposes it
        if hasattr(en_dataset, "truncated_count"):
            logging.info(f"Cumulative Truncated English Samples: {en_dataset.truncated_count}")

        ckpt_dir = os.path.join(args.output_dir, f"epoch_{epoch + 1}")
        os.makedirs(ckpt_dir, exist_ok=True)
        model.backbone.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

        if args.eval_mode:
            model.to('cpu')
            torch.cuda.empty_cache()

            for lang, ref_path in val_files.items():
                pred_path = os.path.join(ckpt_dir, f"preds_{lang.lower()}.jsonl")

                infer_cmd = [
                    "python", "infer.py",
                    "--model_name", ckpt_dir,
                    "--test_file", ref_path,
                    "--output_file", pred_path
                ]

                if lang == "Hindi" and os.path.exists(args.hi_map_path):
                    infer_cmd.extend(["--map_path", args.hi_map_path])
                elif lang == "Kannada" and os.path.exists(args.kn_map_path):
                    infer_cmd.extend(["--map_path", args.kn_map_path])
                elif lang == "Odia" and os.path.exists(args.or_map_path):
                    infer_cmd.extend(["--map_path", args.or_map_path])
                elif lang == "Tulu" and os.path.exists(args.tcy_map_path):
                    infer_cmd.extend(["--map_path", args.tcy_map_path])

                subprocess.run(infer_cmd, check=True)

                eval_script = os.path.abspath("../eval.py")
                eval_cmd = ["python", eval_script, pred_path, ref_path]

                result = subprocess.run(eval_cmd, capture_output=True, text=True)
                logging.info(f"\n--- {lang} Generative Evaluation (Epoch {epoch + 1}) ---")
                logging.info("\n" + result.stdout.strip())
                if result.stderr:
                    logging.error("\n" + result.stderr.strip())

            model.to(device)

        else:
            logging.info("Skipping inference/evaluation because --eval_mode was not set.")

        model.backbone.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
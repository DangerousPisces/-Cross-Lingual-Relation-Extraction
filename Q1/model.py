import os
from transformers import AutoModel
from peft import LoraConfig, get_peft_model, PeftModel, PeftConfig
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, labels):
        labels = labels.view(-1)

        ce = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce

        if self.weight is not None:
            class_w = self.weight.to(logits.device)
            alpha = class_w.gather(0, labels)
            focal = focal * alpha

        return focal 

class REModel(nn.Module):
    # Added dropout_prob parameter with a default of 0.1
    def __init__(self, model_name, hidden_dim, num_labels, class_weights=None, cpt_adapter_path=None, dropout_prob=0.1):
        super().__init__()
        
        # Load the frozen base model
        base_model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
        
        self.hidden_dim = hidden_dim
        self.num_labels = num_labels

        # Handle LoRA initialization: CPT loaded vs. Blank
        if cpt_adapter_path and os.path.exists(cpt_adapter_path):
            print(f"Loading and MERGING language CPT adapter from {cpt_adapter_path}...")
            
            # Load the config and override the task type so PEFT doesn't look for generation functions
            peft_config = PeftConfig.from_pretrained(cpt_adapter_path)
            peft_config.task_type = "FEATURE_EXTRACTION"
            
            # 1. Load the CPT adapter onto the base model using the modified config
            cpt_model = PeftModel.from_pretrained(
                base_model, 
                model_id=cpt_adapter_path,
                config=peft_config
            )
            
            # 2. This embeds the knowledge directly into the transformer layers.
            base_model = cpt_model.merge_and_unload()
            
            if hasattr(base_model, "peft_config"):
                delattr(base_model, "peft_config")
        else:
            print("No CPT adapter found or path invalid. Proceeding with standard base model...")
            
        # 3. Initialize a fresh LoRA for the RE task on top of the base_model (merged or unmerged)
        print("Initializing fresh LoRA adapter for Relation Extraction...")
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj", "v_proj"
            ],
            lora_dropout=0.1,
            bias="none",
            task_type="FEATURE_EXTRACTION"
        )
        
        # get_peft_model automatically freezes base_model and sets only the new LoRA to trainable
        self.backbone = get_peft_model(base_model, lora_config)

        # Classification Head with Dropout
        self.dropout = nn.Dropout(dropout_prob)
        self.head = nn.Linear(self.hidden_dim, self.num_labels)
        
        # Loss Function
        self.criterion = FocalLoss(weight=class_weights, gamma=2.0)

    def forward(self, input_ids, attention_mask=None, labels=None):
        batch_size, _ = input_ids.shape
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state

        # Get the embedding of the last non-padded token for classification
        last_indices = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        x_last = hidden_states[torch.arange(batch_size, device=hidden_states.device), last_indices]

        # Apply dropout to the extracted features
        x_dropped = self.dropout(x_last.float())

        # Pass through classification head
        logits = self.head(x_dropped)

        if labels is not None:
            loss = self.criterion(logits.view(-1, self.num_labels), labels.view(-1))
            return loss, logits

        return logits
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import torch
import torch.nn as nn
import torch.nn.functional as F

class REModel(nn.Module):
    def __init__(self, model_name, hidden_dim=None, num_labels=None, gamma=2.0):
        super().__init__()
        
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj", 
                "k_proj", 
                "v_proj", 
                "o_proj",
                "gate_proj", 
                "up_proj", 
                "down_proj"
            ],
            lora_dropout=0.1,
            bias="none"
        )

        self.backbone = get_peft_model(base_model, lora_config)

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        return outputs.loss, outputs.logits

    def generate(self, **kwargs):
        return self.backbone.generate(**kwargs)
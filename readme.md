Even though I have taken help from the following students and LLMs in terms of discussing ideas and coding practices, all my code is written by me
Laksh Goel, Gemmini

# Cross-Lingual Relation Extraction — System Description

## Task 1: Classification-Based Relation Extraction

**What I built:**
A discriminative relation extraction model built on top of Qwen2.5-1.5B. The backbone is loaded as a feature extractor (not a causal LM), augmented with a LoRA adapter for parameter-efficient fine-tuning, and a linear classification head sits on top. At inference time, I extract the hidden state of the last non-padded token — which in a causal LM acts as a summary representation of the full input — pass it through a dropout layer, and feed it into the classification head to produce logits over all relation types.

The training setup is multilingual from the start. English, Hindi, and Kannada data are combined each epoch with per-language sampling strategies and loss weighting, so the model sees cross-lingual signal throughout training rather than being fine-tuned on English and then adapted.

**Key design choices:**

- **LoRA on attention projections** (`q_proj`, `v_proj`, r=16, α=32): the base model weights are frozen and only the low-rank adapter matrices are updated. This drastically reduces the number of trainable parameters while still allowing meaningful task-specific adaptation. Targeting only the query and value projections (rather than the full attention block) was a deliberate choice to limit the risk of catastrophic forgetting on the backbone's multilingual representations.

- **CPT adapter merging**: the model supports an optional continual pre-training (CPT) adapter path. If provided, the adapter is loaded onto the base model and then merged and unloaded using `merge_and_unload()` before the RE LoRA is initialized. This means the language-specific knowledge from CPT is baked directly into the base weights, and the subsequent RE LoRA trains on top of a stronger starting point — without the overhead of carrying two active adapters at inference time.

- **Focal Loss** (γ=2): standard cross-entropy was replaced with focal loss to address the severe class imbalance inherent in relation extraction datasets, where the NA (no relation) class dominates. Focal loss applies a modulating factor `(1 − pt)^γ` that down-weights well-classified easy examples and concentrates the gradient signal on hard, uncertain, or rare examples. This is particularly important for minority relation types that appear infrequently across all languages.

- **Per-language inverse-frequency class weights**: within each language, class weights are computed as the inverse of each class's frequency, normalized so the most frequent class gets weight 1.0. These weights are used inside the focal loss to further amplify the contribution of rare relation types. Normalization is computed only over classes that actually appear in each language's subset, so a class that is absent from Kannada does not artificially inflate Kannada weights.

- **Language multipliers**: English data receives a lang multiplier of 0.5 while Hindi and Kannada receive 1.0. This is applied as a per-sample scalar multiplied with the class weight before the loss is computed. The motivation is straightforward: English has far more training samples than the Indic languages, so reducing its effective loss contribution prevents it from dominating the gradient signal and crowding out Indic-language learning.

- **Fixed-size minority oversampling**: each epoch, Hindi and Kannada training sets are randomly sampled with replacement to a fixed target size of 400 samples. This creates a predictable and balanced dataset size each epoch regardless of the original Indic dataset sizes, and the random resampling each epoch adds mild augmentation by varying the subset seen.

- **Separate head learning rate**: the classification head is trained at `LR × head_lr_multiplier` (default 2×) relative to the LoRA parameters. The head is randomly initialized at the start of training and needs to learn quickly to map the backbone's representations to the correct label space, while the LoRA updates should remain small to preserve the pretrained features. Separating the learning rates via PyTorch's optimizer parameter groups achieves this directly.

- **Mixed precision with GradScaler**: training uses `torch.amp.autocast` with float16 and a `GradScaler` to handle gradient underflow. The scheduler step is only taken when the scaler does not reduce the loss scale (i.e., when no inf/NaN was detected), preventing the learning rate from advancing after a bad batch.

---

## Task 2: Generative Relation Extraction

**What I built:**
A generative RE model that fine-tunes Qwen2.5-1.5B as a causal language model using LoRA. Rather than extracting a fixed-size embedding and classifying it, the model is trained to generate the relation label as a free-form token sequence. The input is a structured prompt containing the sentence and the two entity spans, and the target output is the relation label string. Loss is computed only on the output tokens via the standard HuggingFace causal LM `labels` mechanism, where input tokens are masked with -100.

This approach is fundamentally different from Task 1. There is no classification head — the model must learn to decode the correct label string token by token. This makes it more flexible (it can potentially generalize to unseen label strings) but also harder to train stably, since the output space is unbounded and the model can hallucinate.

**Key design choices:**

- **Full MLP + attention LoRA** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`): unlike Task 1, all projection layers including the entire feed-forward block are adapted. For a generative task, the feed-forward layers carry much of the factual and linguistic knowledge needed to produce coherent output sequences, so restricting LoRA to only attention projections would leave most of the model's generative capacity untouched. The expanded target modules increase trainable parameters but are necessary for good generation quality.

- **Class-balanced probabilistic sampling** (`get_class_balanced_indices`): rather than hard fixed-size oversampling, a per-class inverse-frequency weight is computed for each language split and samples are drawn via `torch.multinomial` with replacement. The oversampling factor is capped at 5× per class to avoid extreme repetition of very rare examples. This gives softer, stochastic balancing that varies each epoch, which acts as a form of data augmentation.

- **5× oversampling of all Indic languages**: each Indic split (Hindi, Kannada, Odia, Tulu) is upsampled to 5× its original size each epoch. The English set is also resampled to its original size using the same class-balanced scheme. This ensures that the total Indic contribution to each epoch's training data is proportional to the English contribution relative to dataset sizes.

- **Gradient accumulation (8 steps, batch size 8, effective batch 64)**: generative training with causal LM loss is more sensitive to gradient noise than classification, because errors in early tokens compound into later ones. A larger effective batch size smooths the gradient signal and stabilizes training, especially for low-resource Indic language examples where any single batch may contain very few samples of a given relation type.

- **Label padding with -100**: when collating batches, label sequences are padded with -100, which is the standard HuggingFace ignore index for cross-entropy. This ensures the model is not penalized for predicting anything at padding positions, keeping the loss clean and proportional to actual label tokens only.

- **Scheduler warmup with step gating**: the linear warmup scheduler only steps when the GradScaler does not reduce the scale, identical to Task 1. This prevents the learning rate schedule from advancing during numerically unstable batches, which is especially important early in training when the generative head has not yet converged.

---

## Task 3: In-Context Learning with Retrieval Augmentation

**What I built:**
A retrieval-augmented in-context learning (ICL) pipeline using Llama-3-8B-Instruct served via vLLM. No fine-tuning is performed. Instead, for each test example, semantically similar labeled examples are retrieved from the English training set using a FAISS index built on multilingual BGE-M3 embeddings. These examples are assembled into a few-shot prompt and passed to the LLM, which is instructed to output a single relation ID.

The system is designed to work across all five languages (English, Hindi, Kannada, Odia, Tulu) without any language-specific model training. The only language-specific components are the label maps that translate English relation strings to and from native-language strings.

**Key design choices:**

- **Cross-lingual retrieval from English only**: the FAISS index is built exclusively on the English training set. BGE-M3 is a massively multilingual sentence embedder trained on parallel and monolingual data across 100+ languages, so it produces semantically aligned embeddings regardless of input language. A Hindi query about a person's nationality retrieves English examples about nationality, even though the surface forms are completely different. This design avoids the need for any labeled Indic training data at retrieval time and keeps the retrieval pool large and label-diverse.

- **FAISS IndexFlatIP with caching**: inner product search over L2-normalized embeddings is equivalent to cosine similarity. The index and the flattened training pool are saved to disk after the first build and reloaded on subsequent runs, making the pipeline fast to iterate on without re-embedding the full training set each time.

- **Relation flattening before indexing**: training examples with multiple relation mentions are flattened so each (sentence, subject, object, label) tuple becomes its own entry in the retrieval pool. This ensures that retrieval precision operates at the mention level rather than the sentence level, avoiding situations where a retrieved sentence is relevant but its relation mention is not.

- **Balanced few-shot example selection**: raw retrieval results are post-processed by `select_balanced_examples`, which enforces that no single relation type dominates the few-shot context. Non-NA examples are picked one per label first, then NA examples up to a limit, then remaining slots are filled in retrieval order. This is important because nearest-neighbor retrieval tends to return many examples of the same dominant relation type, which would bias the model toward that relation.

- **Relation ID abstraction** (`R0`–`R24`): the full NYT-10 relation strings (e.g., `/people/person/nationality`) are mapped to short numeric IDs. The LLM is prompted to output exactly one ID, and the system prompt lists the full ontology with descriptions mapped to these IDs. This design reduces the output vocabulary the model needs to use, makes parsing deterministic, avoids issues with non-English label strings in multilingual contexts, and significantly reduces hallucination compared to asking the model to reproduce full relation paths.

- **Robust multi-stage output parsing**: because LLMs do not always follow output format instructions perfectly, the parsing function applies multiple strategies in order: regex for bare ID patterns (e.g., `R5`), regex inside JSON-like structures, alias matching against the full label vocabulary, and fuzzy last-segment matching. Only after all strategies fail does it fall back to NA. This makes the pipeline resilient to common model behaviors like wrapping the answer in markdown or adding a brief explanation.

- **Token-budget truncation**: before finalizing each prompt, the token count is checked against `max_prompt_len`. If the prompt is too long, examples are dropped one by one from the end of the few-shot block until the prompt fits. This ensures the LLM always receives a well-formed prompt within its context window, rather than having the end silently truncated, which would corrupt the task instruction.

- **Label map inversion for native output**: each Indic language has a JSON file mapping English relation strings to the native-language equivalent. All predictions are made in English label space and converted to native labels only at write time. This keeps the core pipeline and parsing logic fully language-agnostic, with language-specific behavior isolated to a single dictionary lookup per prediction.

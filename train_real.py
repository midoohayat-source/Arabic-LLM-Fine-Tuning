import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

# 1. Load the 7B Model (fits perfectly in your 16GB VRAM)
max_seq_length = 2048
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 2. Load a real Arabic Dataset (using a small slice of Arabic Alpaca for speed)
dataset = load_dataset("arbml/CIDAR", split="train[:100]")

def format_prompts(examples):
    instructions = examples["instruction"]
    outputs = examples["output"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = f"### Instruction:\n{instruction}\n### Response:\n{output}"
        texts.append(text)
    return { "text" : texts }

dataset = dataset.map(format_prompts, batched=True)

# 3. Setup Training
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 30, # 30 steps so it learns faster
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs_real",
        report_to = "none",
    ),
)

# 4. Start Training
print("Starting REAL 7B Fine-Tuning on RTX 5060 Ti...")
trainer.train()

# 5. SAVE THE MODEL (This is what you put on HuggingFace later)
print("Saving the model...")
model.save_pretrained("my_arabic_model")
tokenizer.save_pretrained("my_arabic_model")
print("MODEL SAVED SUCCESSFULLY!")

# 6. TEST THE MODEL!
print("\n--- TESTING THE FINE-TUNED MODEL ---")
FastLanguageModel.for_inference(model) # Enable native 2x faster inference
inputs = tokenizer(
[
    "### Instruction:\nما هي عاصمة المملكة العربية السعودية؟\n### Response:\n"
], return_tensors = "pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens = 50, use_cache = True)
print(tokenizer.batch_decode(outputs)[0])
import json

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)

import config

MAX_LEN = 1024


def load_examples():
    with open(config.TRAIN_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(example, tok):
    msgs = example["messages"]
    prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs, tokenize=False)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids[:MAX_LEN], "labels": labels[:MAX_LEN]}


def make_collator(pad_id):
    def collate(batch):
        longest = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = longest - len(b["input_ids"])
            ids.append(b["input_ids"] + [pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
    return collate


def load_model_and_tokenizer():
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run this on Google Colab / Kaggle with a GPU runtime.")
    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    return model, tok


def train(model, tok, epochs=3, fp16=True):
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.config.use_cache = False
    model.print_trainable_parameters()

    data = [encode(e, tok) for e in load_examples()]
    print(f"Training on {len(data)} examples")

    args = TrainingArguments(
        output_dir="finetune_out", num_train_epochs=epochs,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        learning_rate=2e-4, logging_steps=5, save_strategy="no",
        fp16=fp16, report_to="none",
    )
    Trainer(model=model, args=args, train_dataset=data,
            data_collator=make_collator(tok.pad_token_id)).train()

    model.save_pretrained(config.LORA_DIR)
    tok.save_pretrained(config.LORA_DIR)
    print(f"Saved LoRA adapter -> {config.LORA_DIR}")


if __name__ == "__main__":
    model, tok = load_model_and_tokenizer()
    train(model, tok)

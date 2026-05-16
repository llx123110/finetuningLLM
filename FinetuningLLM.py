import math
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
 
 
dataset = load_dataset("openai/gsm8k", "main")
 
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer.pad_token = tokenizer.eos_token
 
# Tokenization function adjusted for the specific dataset format
def tokenize_function(examples):
    input_ids_list = []
    labels_list = []
    
    for question, answer in zip(examples["question"], examples["answer"]):
        question_tokens = tokenizer(question, add_special_tokens=False)["input_ids"]
        answer_tokens = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
 
        input_ids = question_tokens + answer_tokens
        labels = [-100] * len(question_tokens) + answer_tokens
 
        input_ids_list.append(input_ids)
        labels_list.append(labels)
    
    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
    }
 
 
# Tokenize the data
train_dataset = dataset["train"].map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
).filter(lambda x: len(x["input_ids"]) <= 512) .shuffle(seed=42)
 
eval_dataset = dataset["test"].map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["test"].column_names,
).filter(lambda x: len(x["input_ids"]) <= 512)
 
print(f"Samples: {len(dataset['train'])} → {len(train_dataset)} (after filtering)")
print(f"Samples: {len(dataset['test'])} → {len(eval_dataset)} (after filtering)")
 
# Optional: Use a smaller subset for faster testing
# train_dataset = train_dataset.select(range(2000))
# eval_dataset = eval_dataset.select(range(1000))
 
 
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
model.config.pad_token_id = tokenizer.pad_token_id
 
# Configuration settings and hyperparameters for fine-tuning
training_args = TrainingArguments(
    output_dir="./qwen-math",
    use_cpu=True,
 
    # Training duration
    num_train_epochs=2,
 
    # Batch size and memory management
    per_device_train_batch_size=5,
    per_device_eval_batch_size=5,
    gradient_accumulation_steps=4,
    
    # Learning rate and regularization
    learning_rate=2e-5,
    weight_decay=0.01,
    max_grad_norm=1.0,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
 
    # Evaluation and checkpointing
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    
    # Logging
    logging_steps=25,
    logging_first_step=True,
)
 
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
 
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
)
 
# Fine-tune the base model
print("Fine-tuning started...")
trainer.train()
 
# Save the final model
trainer.save_model("./qwen-math/final")
tokenizer.save_pretrained("./qwen-math/final")
 
# Evaluate after fine-tuning
eval_results = trainer.evaluate()
print(f"Final Evaluation Loss: {eval_results['eval_loss']:.4f}")
print(f"Perplexity: {math.exp(eval_results['eval_loss']):.2f}")
#https://hackernoon.com/fine-tuning-llms-a-comprehensive-tutorial
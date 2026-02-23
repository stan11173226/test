# RAG 2.0 Training Script (Low VRAM Optimized)
# Phase 2: Sequential Fine-tuning of Embedding and LLM

import os
import gc
import json
import logging
import torch
from datasets import load_dataset, Dataset
from sentence_transformers import SentenceTransformer, InputExample, losses, models, evaluation
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('training.log')
    ]
)

DATASET_FILE = 'rag_dataset.jsonl'
EMBEDDING_MODEL_NAME = 'BAAI/bge-large-zh-v1.5'
LLM_MODEL_NAME = 'Qwen/Qwen2.5-7B-Instruct'
OUTPUT_DIR_EMBEDDING = './fine_tuned_embedding'
OUTPUT_DIR_LLM = './fine_tuned_llm'

def clean_memory():
    """Clears GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()
    logging.info("🧹 Memory cleaned.")

def train_embedding_model():
    """Fine-tunes the embedding model using Contrastive Loss."""
    logging.info("🚀 Starting Embedding Model Fine-tuning...")

    if not os.path.exists(DATASET_FILE):
        logging.error(f"❌ Dataset file '{DATASET_FILE}' not found!")
        return

    # 1. Load Data
    train_examples = []
    with open(DATASET_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            # Use (Query, Context) pairs for retrieval fine-tuning
            train_examples.append(InputExample(texts=[data['query'], data['context']]))

    logging.info(f"📊 Loaded {len(train_examples)} training pairs for embedding model.")

    # 2. Load Model
    # We load the model on CPU first or directly to GPU if it fits.
    # bge-large is manageable.
    word_embedding_model = models.Transformer(EMBEDDING_MODEL_NAME, max_seq_length=512)
    pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
    model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

    # 3. Define Loss
    # MultipleNegativesRankingLoss is great for (query, positive) pairs
    train_loss = losses.MultipleNegativesRankingLoss(model)

    # 4. DataLoader
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=4) # Small batch size for 8GB VRAM

    # 5. Train
    # 1 epoch is usually enough for fine-tuning on small high-quality datasets
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=1,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=OUTPUT_DIR_EMBEDDING,
        show_progress_bar=True
    )

    logging.info(f"✅ Embedding model saved to {OUTPUT_DIR_EMBEDDING}")

    # Cleanup
    del model
    del train_dataloader
    del train_loss
    clean_memory()

def format_instruction(sample):
    """Formats the data for LLM SFT."""
    # Construct a RAG prompt (Consistent with test2_local.py)
    prompt = f"""你是一位名為「東吳AI助理」的智慧助理。你的任務是協助東吳大學的師生與訪客。
請根據以下提供的參考資料,以清晰、友好且準確的方式回答使用者的問題。
回答時請善用 Markdown 語法(如列點、粗體)讓版面易讀。

**重要規則：**
1. 不要在回答中提及「參考資料」、「根據資料」等字眼
2. 不要在回答末尾添加任何「資料來源」、「參考連結」或相關的內容
3. 不要使用 📚、🔗 等表示來源的 emoji
4. 直接回答問題即可，系統會自動在回答下方添加來源連結

### 參考資料:
{sample['context']}

### 使用者問題:
{sample['query']}

### 你的回答:
"""
    return {
        "prompt": prompt,
        "completion": sample['answer']
    }

def train_llm_model():
    """Fine-tunes the LLM using QLoRA."""
    logging.info("🚀 Starting LLM Fine-tuning (QLoRA)...")

    if not os.path.exists(DATASET_FILE):
        logging.error(f"❌ Dataset file '{DATASET_FILE}' not found!")
        return

    # 1. Load Data
    dataset = load_dataset('json', data_files=DATASET_FILE, split='train')
    dataset = dataset.map(format_instruction)
    logging.info(f"📊 Loaded {len(dataset)} samples for LLM training.")

    # 2. Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 3. Load Model
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.use_cache = False # Required for gradient checkpointing
    model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # 4. LoRA Config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR_LLM,
        per_device_train_batch_size=1, # Crucial for 8GB VRAM
        gradient_accumulation_steps=16, # Simulates batch size 16
        learning_rate=2e-4,
        logging_steps=10,
        num_train_epochs=1,
        max_steps=-1, # Train on all data
        save_strategy="no", # Save only at the end to save space
        optim="paged_adamw_8bit", # Memory efficient optimizer
        fp16=True,
        report_to="none",
        gradient_checkpointing=True,
    )

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=training_args,
        tokenizer=tokenizer,
        formatting_func=lambda x: [x['prompt'] + x['completion']], # Simple formatting for single example
        max_seq_length=512, # Limit sequence length to avoid OOM
    )

    # 7. Train
    trainer.train()

    # 8. Save
    trainer.model.save_pretrained(OUTPUT_DIR_LLM)
    logging.info(f"✅ LLM adapter saved to {OUTPUT_DIR_LLM}")

    # Cleanup
    del model
    del trainer
    clean_memory()

if __name__ == "__main__":
    clean_memory()

    # Step 1: Fine-tune Embedding
    try:
        train_embedding_model()
    except Exception as e:
        logging.error(f"❌ Embedding training failed: {e}")
        clean_memory()

    # Step 2: Fine-tune LLM
    try:
        train_llm_model()
    except Exception as e:
        logging.error(f"❌ LLM training failed: {e}")
        clean_memory()

    logging.info("🎉 RAG 2.0 Training Pipeline Complete!")

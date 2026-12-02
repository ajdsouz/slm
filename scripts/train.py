from transformers.tokenization_utils_tokenizers import TokenizersBackend
from transformers.tokenization_utils_sentencepiece import SentencePieceBackend
from slm.model import CausalSLM
from slm.config import ModelConfig
from slm.trainer import Trainer

import argparse
import torch
import torch.nn as nn
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling, AutoTokenizer


parser = argparse.ArgumentParser()

parser.add_argument("--tokenizer", type=str)
parser.add_argument("--train-size", type=float)
parser.add_argument("--dataset_path", type=str)
parser.add_argument("--checkpoint_dir", type=str)
parser.add_argument("--log_dir", type=str)
parser.add_argument("--wandb_project_name", type=str)
parser.add_argument("--wandb_group_name", type=str)
parser.add_argument("--wandb_run_name", type=str)
parser.add_argument("--lr", type=float)
parser.add_argument("--device", type=str)
parser.add_argument("--num_epochs", type=int)
parser.add_argument("--batch_size", type=int)
parser.add_argument("--eval_every", type=int)
parser.add_argument("--save_every", type=int)
parser.add_argument("--grad_accumulation_steps", type=int)


args = parser.parse_args()
tokenizer: TokenizersBackend | None | SentencePieceBackend = AutoTokenizer.from_pretrained(args.tokenizer)

cfg = ModelConfig(
    block_size=128,
    d_model=64,
    d_ffn=128,
    n_layers=3,
    n_heads=2,
    n_kv_heads=2,
    max_positional_embed=32768,
    rmsnorm_eps=1e-06,
    rope_theta=1000000.0,
    dropout=0.0,
    vocab_size=248320,
    activation='silu',
    pad_token_id=tokenizer.pad_token_id,
    tie_word_embeddings=True
)

model = CausalSLM(cfg)

ds = load_from_disk(args.dataset_path)
ds.set_format("torch", columns=["input_ids"])
train_ds = ds['train'].select(range(int(args.train_size * len(ds['train']))))
val_ds = ds['test']

collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

def data_collator(features):
    features = [
        {k: v[:cfg.block_size] if k in ["input_ids", "attention_mask"] else v
         for k, v in feature.items()}
        for feature in features
    ]

    return collator(features)

train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=data_collator)
valid_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=data_collator)

loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

trainer = Trainer(
    config=cfg,
    checkpoint_dir=args.checkpoint_dir,
    log_dir=args.log_dir,
    wandb_project_name=args.wandb_project_name,
    wandb_group_name=args.wandb_group_name,
    wandb_run_name=args.wandb_run_name,
    model=model,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=args.device
)

trainer.train(
    train_dataloader=train_dl,
    val_dataloader=valid_dl,
    num_epochs=args.num_epochs,
    eval_every=args.eval_every,
    save_every=args.save_every,
    grad_accumulation_steps=args.grad_accumulation_steps,
)
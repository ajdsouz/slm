from typing import Literal
from jaxtyping import Float, Shaped, Int
import trackio as wandb
import os
from datetime import datetime
import logging
import argparse
from tqdm import tqdm
import dataclasses
import torch
from torch import Tensor
import torch.nn as nn
import lightning as L


class Trainer:
    def __init__(
            self,
            config,
            checkpoint_dir: str,
            log_dir: str,
            wandb_project_name: str,
            wandb_group_name:str,
            wandb_run_name: str,
            model: nn.Module,
            loss_fn,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
            compile: bool = False,
            device: str = "cuda",
            precision: Literal[16, 32, "16-true", "16-mixed", "bf16-true", "bf16-mixed"] = "bf16-mixed"
    ) -> None:
        L.seed_everything(1337)
        self.fabric = L.Fabric(accelerator=device, precision=precision)
        self.fabric.launch()
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.compile = compile
        self.checkpoint_dir = checkpoint_dir
        self.config = config
        self.epoch: int = 0
        self.global_step: int = 0
        print("Preparing Model & Optimizer")
        self.model, self.optimizer = self.fabric.setup(model, optimizer)
        print("Model and Optimizer prepared!")
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        log_folder = f"{log_dir}/{wandb_group_name}/{wandb_run_name}-{timestamp}"
        os.makedirs(log_folder, exist_ok=True)
        log_file = f"{log_folder}/logging.log"
        # os.mknod(log_file)
        with open(log_file, "w") as f:
            pass

        handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        formatter = logging.Formatter("{levelname:<8} {message}", style="{")
        handler.setFormatter(formatter)
        if not self.logger.handlers:
            self.logger.addHandler(handler)

        if self.compile:
            self.model = torch.compile(self.model)
            self.logger.info("Model is compiled!")

        wandb.init(
            project=wandb_project_name,
            name=f"{wandb_run_name}-{timestamp}",
            config = dataclasses.asdict(config),
            auto_log_cpu=True,
            auto_log_gpu=True
        )
        self.logger.info("============= TRAINING STARTED ==============")

    def _common_step(self, batch) -> torch.Tensor:
        input_ids: Float[Tensor, "batch sequence"] = batch['input_ids']
        attention_mask: Int[Tensor, "batch sequence"] = batch['attention_mask']
        inputs = input_ids[:,:-1]
        attention_mask = attention_mask[:, :-1]
        targets = input_ids[:,1:]

        targets = torch.where(
            attention_mask == 1,
            targets,
            torch.tensor(-100, device=targets.device)
        )
        
        outputs, hidden_state = self.model(inputs, attention_mask)
        output_ids = torch.argmax(outputs, dim=-1)
        
        
        # self.logger.info(f"[LOGITS] Step {self.global_step} | min={outputs.min().item():.2f} max={outputs.max().item():.2f} mean={outputs.mean().item():.3f} std={outputs.std().item():.3f}")
        # self.logger.info(f"[HIDDEN STATES] Step {self.global_step} | min={hidden_state.min().item():.2f} max={hidden_state.max().item():.2f} mean={hidden_state.mean().item():.3f} std={hidden_state.std().item():.3f}")
        loss = self.loss_fn(
            outputs.view(-1, outputs.size(-1)), targets.view(-1)
        )
        return loss


    def evaluate(self, val_dataloader) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in val_dataloader:
                loss = self._common_step(batch)
                total_loss += loss.item()

        return total_loss / len(val_dataloader)

    # def _compute_metrics()

    def train(
            self, 
            train_dataloader, 
            val_dataloader = None,
            num_epochs: int = 1,
            eval_every: int = 5000,
            save_every: int = 5000,
            grad_accumulation_steps: int = 1,
            grad_clip_max_norm: float = 1.0
    ) -> None:
        self.logger.info("Preparing Dataloaders!")
        train_dataloader, val_dataloader = self.fabric.setup_dataloaders(train_dataloader, val_dataloader)
        self.logger.info("Dataloader Preperation Complete. Starting Training!")
        self.tokens_seen = 0
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            total_loss = 0.0
            #tokens_seen = 0
            epoch_steps = 0
            val_loss = None

            with tqdm(total=len(train_dataloader), desc=f"Training Epoch {self.epoch}", dynamic_ncols=True) as pbar:
                for idx, batch in enumerate(train_dataloader):

                    # --------- Training --------
                    # tokens_seen += (batch['input_ids'].size(0) * batch['input_ids'].size(1))
                    self.tokens_seen += batch['input_ids'].numel() # store no. of tokens model has seen in each batch
                    #self.tokens_seen += tokens_seen
                    self.model.train()
                    
                    is_update_step = ((idx + 1) % grad_accumulation_steps == 0) or (idx + 1 == len(train_dataloader))

                    with self.fabric.no_backward_sync(self.model, enabled= not is_update_step):
                        loss = self._common_step(batch)

                        if not torch.isfinite(loss).all():
                            # print(f"Non-finite loss at step {self.global_step} : {loss.item()}")
                            self.logger.info(f"Non-finite loss at step {self.global_step} : {loss.item()}")
                            self.optimizer.zero_grad(set_to_none=True)
                            pbar.update(1)
                            continue

                        loss_scaled = loss / grad_accumulation_steps
                        #loss_scaled.backward()
                        self.fabric.backward(loss_scaled)
                    

                    if is_update_step:
                        grad_norm = self.fabric.clip_gradients(
                            self.model,
                            self.optimizer,
                            max_norm=grad_clip_max_norm
                        )
                        max_grad = max((p.grad.abs().max().item() for p in self.model.parameters() if p.grad is not None), default=0.0)
                        self.logger.info(f"[GRAD] Step {self.global_step} | max abs grad = {max_grad:.4f}")    
                        if torch.isfinite(grad_norm):
                            self.optimizer.step()
                            
                        # self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.scheduler:
                            self.scheduler.step()

                    self.global_step += 1
                    epoch_steps += 1
                    total_loss += loss_scaled.item()

                    current_lr = self.optimizer.param_groups[0]['lr']
                    self.logger.info(f"Train epoch: {self.epoch} step: {self.global_step} Tokens seen: {self.tokens_seen} Train Loss: {loss.item()}")
                    wandb.log({'train_loss': loss.item(), 'total_tokens_seen': self.tokens_seen,'lr': current_lr, 'epoch': self.epoch, 'step': self.global_step}, step=self.global_step)
                
                    # --------- evaluation ---------
                    if self.global_step % eval_every == 0 and val_dataloader and self.global_step > 0 or epoch_steps == len(train_dataloader):
                        val_loss = self.evaluate(val_dataloader)
                        self.logger.info(f"Eval Step: {self.global_step} Tokens seen: {self.tokens_seen} Val Loss : {val_loss}")
                        wandb.log({'val_loss': val_loss, 'total_tokens_seen': self.tokens_seen, 'epoch': self.epoch, 'step': self.global_step}, step=self.global_step)

                    # --------- checkpointing ---------
                    if self.global_step % save_every == 0:
                        self.save_checkpoint()
                        self.logger.info(f"Checkpoint Saved | Train loss: {loss} | Eval loss: {val_loss}")

                    pbar.set_description(f"Train Loss step : {loss.item():.4f} | Val Loss : {val_loss}")
                    pbar.update(1)
                self.logger.info(f"Epoch {self.epoch} ended with train loss {total_loss / epoch_steps} validation loss {val_loss}")


    def predict(self, batch):
        raise NotImplementedError

    def save_checkpoint(self):
        save_path = f"{self.checkpoint_dir}/checkpoint_epoch-{self.epoch}-step-{self.global_step}.pth"
        self.fabric.save(state={
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
        }, path=save_path)
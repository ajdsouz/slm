from typing import Literal
from jaxtyping import Float, Shaped, Int
import trackio as wandb
import os
import re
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
            checkpoint_dir: str, #should be named same as run_name
            log_file: str,
            wandb_project_name: str,
            wandb_run_name: str, # should add model-name-size-LX-HY-str(yyyy-mm-dd) eg: baseline-10M-L5-H8-2026-12-01
            model: nn.Module,
            loss_fn,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
            compile: bool = True,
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
        self._batch_idx: int = -1
        self._total_loss: float = 0.0
        self._tokens_seen: int = 0
        self._train_dataloader = None
        self._resume_batch_idx: int = 0
        self._resume_total_loss: float = 0.0
        self._resume_tokens_seen: int = 0
        self._resume_dataloader_state: dict | None = None
        self._resume_batch_sampler_state: dict | None = None
        print("Preparing Model & Optimizer")
        self.model, self.optimizer = self.fabric.setup(model, optimizer)
        
        print("Model and Optimizer prepared!")
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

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
            name=wandb_run_name,
            config = dataclasses.asdict(config)
        )
        self.logger.info("============= TRAINING STARTED ==============")

    def _common_step(self, batch) -> torch.Tensor:
        input_ids: Float[Tensor, "batch sequence"] = batch['input_ids']
        attention_mask: Int[Tensor, "batch sequence"] = batch['attention_mask']
        inputs = input_ids[:,:-1]
        attention_mask = attention_mask[:, 1:]
        targets = input_ids[:,1:]

        targets = torch.where(
            condition=(attention_mask == 1),
            input=targets,
            other=torch.tensor(-100, device=targets.device)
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
            val_dataloader, #requires both train adn val dataloader
            num_epochs: int = 1,
            eval_every: int = 5000,
            save_every: int = 5000,
            grad_accumulation_steps: int = 1,
            grad_clip_max_norm: float = 1.0,
            resume_from_checkpoint: str | os.PathLike | bool | None = None,
    ) -> None:
        if resume_from_checkpoint is True:
            self.resume_from_checkpoint()
        elif isinstance(resume_from_checkpoint, (str, os.PathLike)):
            self.resume_from_checkpoint(resume_from_checkpoint)

        self.logger.info("Preparing Dataloaders!")
        train_dataloader, val_dataloader = self.fabric.setup_dataloaders(train_dataloader, val_dataloader)
        self._train_dataloader = getattr(train_dataloader, "_dataloader", train_dataloader)
        self.logger.info("Dataloader Preperation Complete. Starting Training!")

        start_batch_idx = self._resume_batch_idx
        self._resume_batch_idx = 0

        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            num_batches = len(train_dataloader)
            if start_batch_idx >= num_batches:
                start_batch_idx = 0
                self._resume_total_loss = 0.0
                self._resume_tokens_seen = 0
                self._resume_dataloader_state = None
                self._resume_batch_sampler_state = None
                batch_sampler = getattr(self._train_dataloader, "batch_sampler", None)
                if hasattr(batch_sampler, "load_state_dict") and hasattr(batch_sampler, "epoch"):
                    batch_sampler.epoch = epoch + 1
                    batch_sampler.batch_idx = 0
                continue

            using_stateful_dl = False
            batch_sampler = getattr(self._train_dataloader, "batch_sampler", None)
            if (
                start_batch_idx > 0
                and self._resume_batch_sampler_state is not None
                and hasattr(batch_sampler, "load_state_dict")
            ):
                batch_sampler.load_state_dict(self._resume_batch_sampler_state)
                self._resume_batch_sampler_state = None
                self._resume_dataloader_state = None
                using_stateful_dl = True
            elif (
                start_batch_idx > 0
                and self._resume_dataloader_state is not None
                and hasattr(self._train_dataloader, "load_state_dict")
            ):
                self._train_dataloader.load_state_dict(self._resume_dataloader_state)
                self._resume_dataloader_state = None
                using_stateful_dl = True

            total_loss = self._resume_total_loss if start_batch_idx > 0 else 0.0
            tokens_seen = self._resume_tokens_seen if start_batch_idx > 0 else 0
            epoch_steps = start_batch_idx
            self._resume_total_loss = 0.0
            self._resume_tokens_seen = 0
            val_loss = None

            with tqdm(total=num_batches, initial=start_batch_idx, desc=f"Training Epoch {self.epoch}", dynamic_ncols=True) as pbar:
                for idx, batch in enumerate(train_dataloader):
                    if using_stateful_dl:
                        batch_idx = start_batch_idx + idx
                    else:
                        if idx < start_batch_idx:
                            continue
                        batch_idx = idx

                    # --------- Training --------
                    # tokens_seen += (batch['input_ids'].size(0) * batch['input_ids'].size(1))\
                    # TODO this calculation will also count padding tokens if present in batch
                    tokens_seen += batch['input_ids'].numel() # store no. of tokens model has seen in each batch
                    self.model.train()
                    
                    is_update_step = ((batch_idx + 1) % grad_accumulation_steps == 0) or (batch_idx + 1 == num_batches)

                    with self.fabric.no_backward_sync(self.model, enabled= not is_update_step):
                        loss = self._common_step(batch)

                        if not torch.isfinite(loss).all():
                            # print(f"Non-finite loss at step {self.global_step} : {loss.item()}")
                            self.logger.info(f"Non-finite loss at step {self.global_step} : {loss.item()}")
                            self.optimizer.zero_grad(set_to_none=True)
                            pbar.update(1)
                            continue

                        loss_scaled = loss / grad_accumulation_steps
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
                    self._batch_idx = batch_idx
                    self._total_loss = total_loss
                    self._tokens_seen = tokens_seen

                    current_lr = self.optimizer.param_groups[0]['lr']
                    self.logger.info(f"Train epoch: {self.epoch} step: {self.global_step} Tokens seen: {tokens_seen} Train Loss: {loss.item()}")
                    wandb.log({'train_loss': loss.item(), 'tokens_seen': tokens_seen, 'lr': current_lr, 'epoch': self.epoch, 'step': self.global_step}, step=self.global_step)
                
                    # --------- evaluation ---------
                    if self.global_step % eval_every == 0 and val_dataloader and self.global_step > 0 or epoch_steps == num_batches:
                        val_loss = self.evaluate(val_dataloader)
                        self.logger.info(f"Eval Step: {self.global_step} Tokens seen: {tokens_seen} Val Loss : {val_loss}")
                        wandb.log({'val_loss': val_loss, 'tokens_seen': tokens_seen, 'epoch': self.epoch, 'step': self.global_step}, step=self.global_step)

                    # --------- checkpointing ---------
                    if self.global_step % save_every == 0:
                        self.save_checkpoint()
                        self.logger.info(f"Checkpoint Saved | Train loss: {loss} | Eval loss: {val_loss}")

                    pbar.set_description(f"Train Loss step : {loss.item():.4f} | Val Loss : {val_loss}")
                    pbar.update(1)
                start_batch_idx = 0
                self.logger.info(f"Epoch {self.epoch} ended with train loss {total_loss / epoch_steps} validation loss {val_loss}")


    def predict(self, batch):
        raise NotImplementedError

    def save_checkpoint(self) -> None:
        save_path = f"{self.checkpoint_dir}/checkpoint_epoch-{self.epoch}-step-{self.global_step}.pth"
        batch_sampler = getattr(self._train_dataloader, "batch_sampler", None)
        batch_sampler_state = None
        if hasattr(batch_sampler, "state_dict"):
            if hasattr(batch_sampler, "batch_idx") and self._batch_idx >= 0:
                batch_sampler.batch_idx = self._batch_idx + 1
            batch_sampler_state = batch_sampler.state_dict()
        dataloader_state = (
            self._train_dataloader.state_dict()
            if self._train_dataloader is not None and hasattr(self._train_dataloader, "state_dict")
            else None
        )
        self.fabric.save(state={
            "epoch": self.epoch,
            "global_step": self.global_step,
            "batch_idx": self._batch_idx,
            "total_loss": self._total_loss,
            "tokens_seen": self._tokens_seen,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "batch_sampler": batch_sampler_state,
            "dataloader": dataloader_state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, path=save_path)

    def _find_latest_checkpoint(self) -> str | None:
        """Return the latest checkpoint path in `self.checkpoint_dir` by (epoch, step)."""
        if not os.path.isdir(self.checkpoint_dir):
            return None

        pattern = re.compile(r"^checkpoint_epoch-(\d+)-step-(\d+)\.pth$")
        parsed_checkpoints: list[tuple[int, int, str]] = []
        fallback_checkpoints: list[str] = []

        for fname in os.listdir(self.checkpoint_dir):
            full_path = os.path.join(self.checkpoint_dir, fname)
            if not os.path.isfile(full_path) or not fname.endswith(".pth"):
                continue
            match = pattern.match(fname)
            if match:
                parsed_checkpoints.append((int(match.group(1)), int(match.group(2)), full_path))
            else:
                fallback_checkpoints.append(full_path)

        if parsed_checkpoints:
            parsed_checkpoints.sort(key=lambda item: (item[0], item[1]))
            return parsed_checkpoints[-1][2]
        if fallback_checkpoints:
            fallback_checkpoints.sort(key=os.path.getmtime)
            return fallback_checkpoints[-1]
        return None

    def resume_from_checkpoint(
        self,
        checkpoint_path: str | os.PathLike | None = None,
    ) -> str | None:
        """Restore model, optimizer, scheduler, and exact batch position from a checkpoint."""
        if checkpoint_path is None:
            resolved_path = self._find_latest_checkpoint()
            if resolved_path is None:
                self.logger.info(f"No checkpoints found in {self.checkpoint_dir}; starting fresh.")
                return None
        else:
            resolved_path = os.fspath(checkpoint_path)
            if not os.path.isfile(resolved_path):
                raise FileNotFoundError(f"Checkpoint not found: {resolved_path}")

        checkpoint = self.fabric.load(resolved_path, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None and checkpoint.get("scheduler") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        self.epoch = int(checkpoint["epoch"])
        self.global_step = int(checkpoint["global_step"])
        self._batch_idx = int(checkpoint.get("batch_idx", -1))
        self._resume_batch_idx = self._batch_idx + 1
        self._resume_total_loss = float(checkpoint.get("total_loss", 0.0))
        self._resume_tokens_seen = int(checkpoint.get("tokens_seen", 0))
        self._resume_batch_sampler_state = checkpoint.get("batch_sampler")
        self._resume_dataloader_state = checkpoint.get("dataloader")

        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

        self.logger.info(
            f"Resumed from checkpoint {resolved_path} "
            f"(epoch={self.epoch}, global_step={self.global_step}, next_batch_idx={self._resume_batch_idx})"
        )
        return resolved_path




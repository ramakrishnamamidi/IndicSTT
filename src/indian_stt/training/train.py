"""
Training script for Indian STT models.

Provides a flexible Trainer class with support for:
- Mixed precision training
- Gradient accumulation
- Checkpointing
- Evaluation during training
- Logging (console, file, wandb)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

from indian_stt.config.settings import Settings, TrainingConfig
from indian_stt.training.callbacks import Callback
from indian_stt.training.schedules import get_scheduler
from indian_stt.utils.logging import LoggerMixin
from indian_stt.utils.timing import Timer


class Trainer(LoggerMixin):
    """
    Main trainer class for ASR models.
    
    Handles training loop with support for modern training techniques
    like mixed precision, gradient accumulation, and callbacks.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[Optimizer] = None,
        config: Optional[TrainingConfig] = None,
        callbacks: Optional[List[Callback]] = None,
        device: str = "cuda",
    ) -> None:
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer (creates AdamW if None)
            config: Training configuration
            callbacks: List of callbacks
            device: Device for training
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Configuration
        self.config = config or TrainingConfig()
        
        # Optimizer
        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        # Learning rate scheduler
        self.scheduler = get_scheduler(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=len(train_loader) * self.config.num_epochs,
        )
        
        # Mixed precision
        self.use_amp = self.config.mixed_precision in {"fp16", "bf16"}
        self.scaler = GradScaler() if self.use_amp else None
        
        # Callbacks
        self.callbacks = callbacks or []
        
        # State
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        
        # Output directory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Trainer initialized (device={device}, amp={self.use_amp})")
    
    def train(self) -> Dict[str, Any]:
        """
        Run training loop.
        
        Returns:
            Training statistics
        """
        self.logger.info(
            f"Starting training: {self.config.num_epochs} epochs, "
            f"{len(self.train_loader)} steps per epoch"
        )
        
        # Call on_train_begin callbacks
        for callback in self.callbacks:
            callback.on_train_begin(self)
        
        stats = {
            "train_loss": [],
            "val_loss": [],
            "best_val_loss": self.best_val_loss,
        }
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Call on_epoch_begin callbacks
            for callback in self.callbacks:
                callback.on_epoch_begin(self, epoch)
            
            # Train one epoch
            train_loss = self._train_epoch()
            stats["train_loss"].append(train_loss)
            
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}: train_loss={train_loss:.4f}")
            
            # Validation
            if self.val_loader is not None:
                val_loss = self._validate()
                stats["val_loss"].append(val_loss)
                self.logger.info(f"Validation loss: {val_loss:.4f}")
                
                # Update best loss
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    stats["best_val_loss"] = val_loss
                    self.logger.info(f"New best validation loss: {val_loss:.4f}")
            
            # Call on_epoch_end callbacks
            for callback in self.callbacks:
                callback.on_epoch_end(self, epoch, {"train_loss": train_loss})
        
        # Call on_train_end callbacks
        for callback in self.callbacks:
            callback.on_train_end(self)
        
        self.logger.info("Training complete")
        
        return stats
    
    def _train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            loss = self._train_step(batch)
            total_loss += loss
            num_batches += 1
            
            # Logging
            if (batch_idx + 1) % self.config.logging_steps == 0:
                avg_loss = total_loss / num_batches
                self.logger.debug(
                    f"Step {self.global_step}: loss={loss:.4f}, avg_loss={avg_loss:.4f}"
                )
            
            # Save checkpoint
            if (batch_idx + 1) % self.config.save_steps == 0:
                self._save_checkpoint()
        
        return total_loss / num_batches
    
    def _train_step(self, batch: Dict[str, Any]) -> float:
        """
        Execute one training step.
        
        Args:
            batch: Batch of data
            
        Returns:
            Loss value
        """
        # Move batch to device
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        # Forward pass with mixed precision
        if self.use_amp:
            with autocast():
                outputs = self.model(**batch)
                loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
        else:
            outputs = self.model(**batch)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
        
        # Scale loss for gradient accumulation
        loss = loss / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Update weights
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        self.global_step += 1
        
        return loss.item() * self.config.gradient_accumulation_steps
    
    @torch.no_grad()
    def _validate(self) -> float:
        """
        Run validation.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            # Forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(**batch)
                    loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
            else:
                outputs = self.model(**batch)
                loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _save_checkpoint(self, filename: Optional[str] = None) -> None:
        """
        Save training checkpoint.
        
        Args:
            filename: Checkpoint filename (auto-generated if None)
        """
        if filename is None:
            filename = f"checkpoint_step_{self.global_step}.pt"
        
        checkpoint_path = self.output_dir / filename
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            "best_val_loss": self.best_val_loss,
            "config": self.config.model_dump(),
        }
        
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """
        Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.current_epoch = checkpoint["current_epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")

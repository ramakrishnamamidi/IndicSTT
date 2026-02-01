"""
Training callbacks for monitoring and controlling training.

Provides callbacks for:
- Checkpointing
- Early stopping
- Logging (wandb, tensorboard)
- Custom callbacks
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class Callback(ABC):
    """Base class for training callbacks."""
    
    def on_train_begin(self, trainer: Any) -> None:
        """Called at the beginning of training."""
        pass
    
    def on_train_end(self, trainer: Any) -> None:
        """Called at the end of training."""
        pass
    
    def on_epoch_begin(self, trainer: Any, epoch: int) -> None:
        """Called at the beginning of each epoch."""
        pass
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Called at the end of each epoch."""
        pass
    
    def on_batch_begin(self, trainer: Any, batch: int) -> None:
        """Called at the beginning of each batch."""
        pass
    
    def on_batch_end(self, trainer: Any, batch: int, logs: Dict[str, Any]) -> None:
        """Called at the end of each batch."""
        pass


class Checkpoint(Callback):
    """
    Checkpoint callback for saving model during training.
    
    Saves checkpoints at regular intervals or when validation improves.
    """
    
    def __init__(
        self,
        output_dir: Path,
        save_best_only: bool = False,
        monitor: str = "val_loss",
        mode: str = "min",
        save_frequency: int = 1,
    ) -> None:
        """
        Initialize checkpoint callback.
        
        Args:
            output_dir: Directory to save checkpoints
            save_best_only: Only save when monitor improves
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_frequency: Save every N epochs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        self.save_frequency = save_frequency
        
        self.best_value = float("inf") if mode == "min" else float("-inf")
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Save checkpoint at epoch end."""
        if (epoch + 1) % self.save_frequency != 0:
            return
        
        # Check if we should save
        should_save = True
        
        if self.save_best_only and self.monitor in logs:
            current_value = logs[self.monitor]
            
            if self.mode == "min":
                is_better = current_value < self.best_value
            else:
                is_better = current_value > self.best_value
            
            if is_better:
                self.best_value = current_value
                should_save = True
                logger.info(f"New best {self.monitor}: {current_value:.4f}")
            else:
                should_save = False
        
        if should_save:
            filename = f"checkpoint_epoch_{epoch + 1}.pt"
            trainer._save_checkpoint(filename)
            
            # Also save as "best" if monitoring
            if self.save_best_only:
                trainer._save_checkpoint("best_model.pt")


class EarlyStopping(Callback):
    """
    Early stopping callback to stop training when metric stops improving.
    """
    
    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        mode: str = "min",
        min_delta: float = 0.0,
    ) -> None:
        """
        Initialize early stopping callback.
        
        Args:
            monitor: Metric to monitor
            patience: Number of epochs with no improvement to wait
            mode: 'min' or 'max'
            min_delta: Minimum change to qualify as improvement
        """
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.wait = 0
        self.stopped_epoch = 0
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Check for early stopping at epoch end."""
        if self.monitor not in logs:
            return
        
        current_value = logs[self.monitor]
        
        if self.mode == "min":
            is_better = current_value < (self.best_value - self.min_delta)
        else:
            is_better = current_value > (self.best_value + self.min_delta)
        
        if is_better:
            self.best_value = current_value
            self.wait = 0
        else:
            self.wait += 1
            
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                logger.info(
                    f"Early stopping triggered after {epoch + 1} epochs "
                    f"(best {self.monitor}: {self.best_value:.4f})"
                )
                # Signal trainer to stop
                trainer.should_stop = True
    
    def on_train_end(self, trainer: Any) -> None:
        """Log early stopping info at training end."""
        if self.stopped_epoch > 0:
            logger.info(f"Training stopped at epoch {self.stopped_epoch + 1}")


class WandbLogger(Callback):
    """
    Weights & Biases logging callback.
    
    Logs metrics, hyperparameters, and artifacts to wandb.
    """
    
    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ) -> None:
        """
        Initialize wandb logger.
        
        Args:
            project: wandb project name
            name: Run name
            config: Configuration to log
            tags: Run tags
        """
        self.project = project
        self.name = name
        self.config = config
        self.tags = tags
        self.run = None
        
        try:
            import wandb
            self.wandb = wandb
            self.available = True
        except ImportError:
            logger.warning("wandb not installed, logging disabled")
            self.available = False
    
    def on_train_begin(self, trainer: Any) -> None:
        """Initialize wandb run at training start."""
        if not self.available:
            return
        
        self.run = self.wandb.init(
            project=self.project,
            name=self.name,
            config=self.config,
            tags=self.tags,
        )
        
        logger.info(f"Initialized wandb run: {self.run.name}")
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Log metrics at epoch end."""
        if not self.available or self.run is None:
            return
        
        # Log metrics
        self.wandb.log({"epoch": epoch + 1, **logs})
    
    def on_train_end(self, trainer: Any) -> None:
        """Finish wandb run at training end."""
        if not self.available or self.run is None:
            return
        
        self.run.finish()
        logger.info("Finished wandb run")


class TensorBoardLogger(Callback):
    """
    TensorBoard logging callback.
    
    Logs metrics and hyperparameters to TensorBoard.
    """
    
    def __init__(self, log_dir: Path) -> None:
        """
        Initialize TensorBoard logger.
        
        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
            self.available = True
            logger.info(f"TensorBoard logging to {self.log_dir}")
        except ImportError:
            logger.warning("tensorboard not installed, logging disabled")
            self.available = False
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Log metrics at epoch end."""
        if not self.available:
            return
        
        for name, value in logs.items():
            self.writer.add_scalar(name, value, epoch + 1)
    
    def on_train_end(self, trainer: Any) -> None:
        """Close TensorBoard writer at training end."""
        if not self.available:
            return
        
        self.writer.close()
        logger.info("Closed TensorBoard writer")


class ProgressLogger(Callback):
    """
    Simple progress logging callback.
    
    Logs training progress to console.
    """
    
    def __init__(self, log_frequency: int = 10) -> None:
        """
        Initialize progress logger.
        
        Args:
            log_frequency: Log every N batches
        """
        self.log_frequency = log_frequency
    
    def on_epoch_begin(self, trainer: Any, epoch: int) -> None:
        """Log epoch start."""
        logger.info(f"Starting epoch {epoch + 1}/{trainer.config.num_epochs}")
    
    def on_epoch_end(self, trainer: Any, epoch: int, logs: Dict[str, Any]) -> None:
        """Log epoch end with metrics."""
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in logs.items()])
        logger.info(f"Epoch {epoch + 1} complete: {metrics_str}")

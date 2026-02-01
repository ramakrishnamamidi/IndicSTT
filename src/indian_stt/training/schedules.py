"""
Learning rate schedulers for training.

Provides various scheduler strategies with warmup support.
"""

from typing import Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_linear_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create linear learning rate schedule with warmup.
    
    Args:
        optimizer: Optimizer
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        last_epoch: Last epoch number
        
    Returns:
        Learning rate scheduler
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) / 
            float(max(1, num_training_steps - num_warmup_steps))
        )
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create cosine learning rate schedule with warmup.
    
    Args:
        optimizer: Optimizer
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        num_cycles: Number of cosine cycles
        last_epoch: Last epoch number
        
    Returns:
        Learning rate scheduler
    """
    import math
    
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_scheduler(
    optimizer: Optimizer,
    schedule_type: str = "linear",
    num_warmup_steps: int = 0,
    num_training_steps: int = 1000,
    **kwargs,
) -> LambdaLR:
    """
    Factory function to get learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        schedule_type: Scheduler type ('linear', 'cosine')
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total training steps
        **kwargs: Additional scheduler parameters
        
    Returns:
        Learning rate scheduler
    """
    if schedule_type == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
            num_training_steps,
        )
    elif schedule_type == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps,
            num_training_steps,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

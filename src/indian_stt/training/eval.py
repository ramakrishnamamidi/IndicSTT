"""
Evaluation utilities for ASR models.

Computes metrics like WER (Word Error Rate) and CER (Character Error Rate).
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from jiwer import cer, wer
from torch.utils.data import DataLoader

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


def compute_wer(predictions: List[str], references: List[str]) -> float:
    """
    Compute Word Error Rate.
    
    Args:
        predictions: List of predicted texts
        references: List of reference texts
        
    Returns:
        WER as a percentage
    """
    return wer(references, predictions) * 100


def compute_cer(predictions: List[str], references: List[str]) -> float:
    """
    Compute Character Error Rate.
    
    Args:
        predictions: List of predicted texts
        references: List of reference texts
        
    Returns:
        CER as a percentage
    """
    return cer(references, predictions) * 100


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    processor: Any,
    device: str = "cuda",
    max_samples: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        processor: Processor for decoding
        device: Device for evaluation
        max_samples: Maximum number of samples to evaluate
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    model.to(device)
    
    all_predictions = []
    all_references = []
    
    num_samples = 0
    
    logger.info("Starting evaluation...")
    
    for batch in data_loader:
        # Move to device
        audio = batch["audio"].to(device)
        references = batch["transcripts"]
        
        # Forward pass
        outputs = model(audio)
        
        # Decode predictions
        if hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs
        
        predicted_ids = torch.argmax(logits, dim=-1)
        predictions = processor.batch_decode(predicted_ids)
        
        all_predictions.extend(predictions)
        all_references.extend(references)
        
        num_samples += len(references)
        
        if max_samples and num_samples >= max_samples:
            break
    
    # Compute metrics
    wer_score = compute_wer(all_predictions, all_references)
    cer_score = compute_cer(all_predictions, all_references)
    
    metrics = {
        "wer": wer_score,
        "cer": cer_score,
        "num_samples": num_samples,
    }
    
    logger.info(
        f"Evaluation complete: WER={wer_score:.2f}%, CER={cer_score:.2f}% "
        f"({num_samples} samples)"
    )
    
    return metrics


def print_evaluation_report(
    metrics: Dict[str, float],
    output_path: Optional[str] = None,
) -> None:
    """
    Print evaluation report.
    
    Args:
        metrics: Evaluation metrics
        output_path: Optional path to save report
    """
    report = f"""
Evaluation Report
================
WER: {metrics['wer']:.2f}%
CER: {metrics['cer']:.2f}%
Samples: {metrics['num_samples']}
"""
    
    print(report)
    
    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        logger.info(f"Saved evaluation report to {output_path}")

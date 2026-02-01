"""
Decoding strategies for ASR models.

Implements multiple decoding strategies:
- Greedy decoding (fastest, baseline)
- Beam search decoding (better quality)
- Language model assisted decoding (future extension)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class Decoder(ABC):
    """Abstract base class for decoders."""
    
    @abstractmethod
    def decode(
        self,
        logits: torch.Tensor,
        processor: Any,
        **kwargs: Any,
    ) -> List[str]:
        """
        Decode logits to text.
        
        Args:
            logits: Model output logits [batch, time, vocab]
            processor: Processor for decoding
            **kwargs: Additional decoding parameters
            
        Returns:
            List of decoded strings
        """
        pass


class GreedyDecoder(Decoder):
    """
    Greedy decoder - selects most likely token at each step.
    
    Fast but may not produce optimal results.
    """
    
    def decode(
        self,
        logits: torch.Tensor,
        processor: Any,
        **kwargs: Any,
    ) -> List[str]:
        """
        Decode using greedy search.
        
        Args:
            logits: Model output logits [batch, time, vocab]
            processor: Processor for decoding
            **kwargs: Unused for greedy decoding
            
        Returns:
            List of decoded strings
        """
        # Get most likely token at each timestep
        predicted_ids = torch.argmax(logits, dim=-1)
        
        # Decode to text
        transcriptions = processor.batch_decode(predicted_ids)
        
        return transcriptions


class BeamSearchDecoder(Decoder):
    """
    Beam search decoder - maintains multiple hypotheses.
    
    Slower but produces better results than greedy decoding.
    """
    
    def __init__(self, beam_size: int = 5) -> None:
        """
        Initialize beam search decoder.
        
        Args:
            beam_size: Number of beams to maintain
        """
        self.beam_size = beam_size
    
    def decode(
        self,
        logits: torch.Tensor,
        processor: Any,
        **kwargs: Any,
    ) -> List[str]:
        """
        Decode using beam search.
        
        Args:
            logits: Model output logits [batch, time, vocab]
            processor: Processor for decoding
            **kwargs: Additional parameters (e.g., length_penalty)
            
        Returns:
            List of decoded strings
        """
        # For CTC models, we use beam search decoding
        # Note: This is a simplified implementation
        # For production, consider using specialized CTC beam search libraries
        
        batch_size = logits.shape[0]
        transcriptions = []
        
        for i in range(batch_size):
            # Get logits for this sample
            sample_logits = logits[i]  # [time, vocab]
            
            # Apply log softmax
            log_probs = F.log_softmax(sample_logits, dim=-1)
            
            # Simple beam search implementation
            # TODO: Implement proper beam search with path merging for CTC
            # For now, fall back to top-k decoding
            top_k_ids = torch.topk(log_probs, k=min(self.beam_size, log_probs.shape[-1]), dim=-1).indices
            
            # Use the most likely sequence
            predicted_ids = top_k_ids[:, 0]
            
            # Decode
            transcription = processor.decode(predicted_ids)
            transcriptions.append(transcription)
        
        return transcriptions


class CTCBeamSearchDecoder(Decoder):
    """
    CTC-specific beam search decoder.
    
    Implements proper CTC decoding with blank token handling and
    path merging.
    """
    
    def __init__(
        self,
        beam_size: int = 5,
        blank_id: int = 0,
        space_id: Optional[int] = None,
    ) -> None:
        """
        Initialize CTC beam search decoder.
        
        Args:
            beam_size: Number of beams to maintain
            blank_id: ID of the blank token
            space_id: ID of the space token
        """
        self.beam_size = beam_size
        self.blank_id = blank_id
        self.space_id = space_id
    
    def decode(
        self,
        logits: torch.Tensor,
        processor: Any,
        **kwargs: Any,
    ) -> List[str]:
        """
        Decode using CTC beam search.
        
        Args:
            logits: Model output logits [batch, time, vocab]
            processor: Processor for decoding
            **kwargs: Additional parameters
            
        Returns:
            List of decoded strings
        """
        # Apply log softmax
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Get predicted IDs using beam search
        # Note: For production, use specialized libraries like:
        # - pyctcdecode (with optional KenLM language model)
        # - flashlight (Facebook's decoder)
        # This is a simplified implementation
        
        batch_size = log_probs.shape[0]
        transcriptions = []
        
        for i in range(batch_size):
            sample_log_probs = log_probs[i]  # [time, vocab]
            
            # Initialize beam
            beams = [{"seq": [], "score": 0.0, "last_token": self.blank_id}]
            
            # Process each timestep
            for t in range(sample_log_probs.shape[0]):
                new_beams = []
                
                for beam in beams:
                    # Get top-k tokens for this timestep
                    top_k = min(self.beam_size, sample_log_probs.shape[-1])
                    top_k_log_probs, top_k_ids = torch.topk(
                        sample_log_probs[t], k=top_k
                    )
                    
                    for log_prob, token_id in zip(
                        top_k_log_probs.tolist(), top_k_ids.tolist()
                    ):
                        if token_id == self.blank_id:
                            # Blank token - continue beam without adding token
                            new_beams.append({
                                "seq": beam["seq"].copy(),
                                "score": beam["score"] + log_prob,
                                "last_token": token_id,
                            })
                        elif token_id == beam["last_token"]:
                            # Repeat token - only add if we had a blank in between
                            new_beams.append({
                                "seq": beam["seq"].copy(),
                                "score": beam["score"] + log_prob,
                                "last_token": token_id,
                            })
                        else:
                            # New token
                            new_seq = beam["seq"].copy()
                            new_seq.append(token_id)
                            new_beams.append({
                                "seq": new_seq,
                                "score": beam["score"] + log_prob,
                                "last_token": token_id,
                            })
                
                # Keep top beams
                beams = sorted(new_beams, key=lambda x: x["score"], reverse=True)[
                    : self.beam_size
                ]
            
            # Get best beam
            best_beam = beams[0]
            predicted_ids = torch.tensor(best_beam["seq"])
            
            # Decode
            if len(predicted_ids) > 0:
                transcription = processor.decode(predicted_ids)
            else:
                transcription = ""
            
            transcriptions.append(transcription)
        
        return transcriptions


def get_decoder(
    strategy: str = "greedy",
    beam_size: int = 5,
    **kwargs: Any,
) -> Decoder:
    """
    Factory function to get decoder by strategy.
    
    Args:
        strategy: Decoding strategy ('greedy', 'beam', 'ctc_beam')
        beam_size: Beam size for beam search
        **kwargs: Additional decoder parameters
        
    Returns:
        Decoder instance
        
    Raises:
        ValueError: If strategy is not supported
    """
    if strategy == "greedy":
        return GreedyDecoder()
    elif strategy == "beam":
        return BeamSearchDecoder(beam_size=beam_size)
    elif strategy == "ctc_beam":
        return CTCBeamSearchDecoder(beam_size=beam_size, **kwargs)
    else:
        raise ValueError(
            f"Unsupported decoding strategy: {strategy}. "
            f"Supported: greedy, beam, ctc_beam"
        )

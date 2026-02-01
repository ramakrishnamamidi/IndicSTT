"""
Vocabulary management for ASR models.

Handles character-level and subword-level vocabularies for Indian languages.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class Vocabulary:
    """
    Vocabulary manager for ASR.
    
    Supports character-level and subword-level vocabularies with special tokens.
    """
    
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<s>"
    EOS_TOKEN = "</s>"
    BLANK_TOKEN = "<blank>"
    
    def __init__(
        self,
        tokens: Optional[List[str]] = None,
        add_special_tokens: bool = True,
    ) -> None:
        """
        Initialize vocabulary.
        
        Args:
            tokens: List of tokens (characters or subwords)
            add_special_tokens: Add special tokens
        """
        self.tokens: List[str] = []
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        
        if add_special_tokens:
            self._add_special_tokens()
        
        if tokens:
            for token in tokens:
                self.add_token(token)
        
        logger.info(f"Initialized vocabulary with {len(self)} tokens")
    
    def _add_special_tokens(self) -> None:
        """Add special tokens to vocabulary."""
        special_tokens = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.BLANK_TOKEN,
        ]
        
        for token in special_tokens:
            if token not in self.token_to_id:
                idx = len(self.tokens)
                self.tokens.append(token)
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token
    
    def add_token(self, token: str) -> int:
        """
        Add token to vocabulary.
        
        Args:
            token: Token to add
            
        Returns:
            Token ID
        """
        if token not in self.token_to_id:
            idx = len(self.tokens)
            self.tokens.append(token)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
            return idx
        return self.token_to_id[token]
    
    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Text to encode
            add_bos: Add beginning-of-sequence token
            add_eos: Add end-of-sequence token
            
        Returns:
            List of token IDs
        """
        ids = []
        
        if add_bos:
            ids.append(self.token_to_id[self.BOS_TOKEN])
        
        for char in text:
            if char in self.token_to_id:
                ids.append(self.token_to_id[char])
            else:
                ids.append(self.token_to_id[self.UNK_TOKEN])
        
        if add_eos:
            ids.append(self.token_to_id[self.EOS_TOKEN])
        
        return ids
    
    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs to text.
        
        Args:
            ids: List of token IDs
            skip_special_tokens: Skip special tokens in output
            
        Returns:
            Decoded text
        """
        special_tokens = {
            self.token_to_id.get(token)
            for token in [
                self.PAD_TOKEN,
                self.BOS_TOKEN,
                self.EOS_TOKEN,
                self.BLANK_TOKEN,
            ]
            if token in self.token_to_id
        }
        
        tokens = []
        for token_id in ids:
            if skip_special_tokens and token_id in special_tokens:
                continue
            
            if token_id in self.id_to_token:
                tokens.append(self.id_to_token[token_id])
        
        return "".join(tokens)
    
    def __len__(self) -> int:
        """Get vocabulary size."""
        return len(self.tokens)
    
    def __contains__(self, token: str) -> bool:
        """Check if token is in vocabulary."""
        return token in self.token_to_id
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save vocabulary to file.
        
        Args:
            path: Output path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        vocab_dict = {
            "tokens": self.tokens,
            "token_to_id": self.token_to_id,
        }
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(vocab_dict, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved vocabulary to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "Vocabulary":
        """
        Load vocabulary from file.
        
        Args:
            path: Input path
            
        Returns:
            Vocabulary instance
        """
        path = Path(path)
        
        with open(path, "r", encoding="utf-8") as f:
            vocab_dict = json.load(f)
        
        vocab = cls(add_special_tokens=False)
        vocab.tokens = vocab_dict["tokens"]
        vocab.token_to_id = {k: int(v) for k, v in vocab_dict["token_to_id"].items()}
        vocab.id_to_token = {int(k): v for k, v in vocab_dict.get("id_to_token", {}).items()}
        
        # Rebuild id_to_token if not in file
        if not vocab.id_to_token:
            vocab.id_to_token = {v: k for k, v in vocab.token_to_id.items()}
        
        logger.info(f"Loaded vocabulary from {path} ({len(vocab)} tokens)")
        
        return vocab
    
    @classmethod
    def from_text(
        cls,
        texts: List[str],
        add_special_tokens: bool = True,
    ) -> "Vocabulary":
        """
        Build vocabulary from text corpus.
        
        Args:
            texts: List of text samples
            add_special_tokens: Add special tokens
            
        Returns:
            Vocabulary instance
        """
        # Collect unique characters
        chars = set()
        for text in texts:
            chars.update(text)
        
        # Sort for consistency
        sorted_chars = sorted(chars)
        
        vocab = cls(tokens=sorted_chars, add_special_tokens=add_special_tokens)
        
        logger.info(f"Built vocabulary from {len(texts)} texts ({len(vocab)} tokens)")
        
        return vocab

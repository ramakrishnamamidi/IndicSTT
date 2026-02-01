"""
Dataset loaders for Indian ASR.

Supports multiple dataset sources:
- Common Voice (Hindi, Tamil, Bengali, etc.)
- AI4Bharat datasets
- Vakyansh datasets
- Custom datasets
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from indian_stt.data.preprocessing import AudioPreprocessor
from indian_stt.utils.audio_io import AudioLoader
from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


class ASRDataset(Dataset):
    """
    Base ASR dataset class.
    
    Handles audio loading, preprocessing, and text encoding for training.
    """
    
    def __init__(
        self,
        audio_paths: List[Union[str, Path]],
        transcripts: List[str],
        audio_loader: Optional[AudioLoader] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
        transform: Optional[Callable] = None,
        target_sr: int = 16000,
    ) -> None:
        """
        Initialize ASR dataset.
        
        Args:
            audio_paths: List of audio file paths
            transcripts: List of transcripts (same order as audio_paths)
            audio_loader: Audio loader instance
            preprocessor: Audio preprocessor instance
            transform: Optional transform function
            target_sr: Target sample rate
        """
        if len(audio_paths) != len(transcripts):
            raise ValueError(
                f"Number of audio files ({len(audio_paths)}) must match "
                f"number of transcripts ({len(transcripts)})"
            )
        
        self.audio_paths = [Path(p) for p in audio_paths]
        self.transcripts = transcripts
        self.target_sr = target_sr
        
        self.audio_loader = audio_loader or AudioLoader(
            target_sr=target_sr,
            mono=True,
        )
        
        self.preprocessor = preprocessor or AudioPreprocessor(
            target_sr=target_sr,
            normalize=True,
            trim_silence=True,
        )
        
        self.transform = transform
        
        logger.info(f"Initialized dataset with {len(self)} samples")
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.audio_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get dataset item.
        
        Args:
            idx: Item index
            
        Returns:
            Dictionary with 'audio', 'transcript', 'audio_path', 'sr'
        """
        audio_path = self.audio_paths[idx]
        transcript = self.transcripts[idx]
        
        # Load audio
        audio, sr = self.audio_loader.load(audio_path)
        
        # Preprocess
        audio, sr = self.preprocessor.preprocess(audio, sr)
        
        # Apply transform if provided
        if self.transform:
            audio = self.transform(audio)
        
        return {
            "audio": audio,
            "transcript": transcript,
            "audio_path": str(audio_path),
            "sr": sr,
        }


class CommonVoiceDataset(ASRDataset):
    """
    Common Voice dataset loader.
    
    Compatible with Mozilla Common Voice datasets for Indian languages.
    """
    
    @classmethod
    def from_tsv(
        cls,
        tsv_path: Union[str, Path],
        audio_dir: Union[str, Path],
        split: str = "train",
        max_duration: Optional[float] = None,
        **kwargs: Any,
    ) -> "CommonVoiceDataset":
        """
        Load Common Voice dataset from TSV file.
        
        Args:
            tsv_path: Path to TSV file (train.tsv, dev.tsv, test.tsv)
            audio_dir: Directory containing audio clips
            split: Dataset split name
            max_duration: Maximum audio duration in seconds
            **kwargs: Additional arguments for ASRDataset
            
        Returns:
            CommonVoiceDataset instance
        """
        import csv
        
        tsv_path = Path(tsv_path)
        audio_dir = Path(audio_dir)
        
        audio_paths = []
        transcripts = []
        
        logger.info(f"Loading Common Voice dataset from {tsv_path}")
        
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            
            for row in reader:
                # Get audio path
                clip_path = audio_dir / row["path"]
                
                # Filter by duration if specified
                if max_duration is not None:
                    # Duration is in the TSV in some versions
                    duration = float(row.get("duration", 0))
                    if duration > max_duration:
                        continue
                
                if clip_path.exists():
                    audio_paths.append(clip_path)
                    transcripts.append(row["sentence"])
        
        logger.info(f"Loaded {len(audio_paths)} samples from {split} split")
        
        return cls(audio_paths, transcripts, **kwargs)


class AI4BharatDataset(ASRDataset):
    """
    AI4Bharat dataset loader.
    
    Compatible with AI4Bharat Indic ASR datasets.
    """
    
    @classmethod
    def from_manifest(
        cls,
        manifest_path: Union[str, Path],
        audio_dir: Optional[Union[str, Path]] = None,
        **kwargs: Any,
    ) -> "AI4BharatDataset":
        """
        Load AI4Bharat dataset from manifest file.
        
        Args:
            manifest_path: Path to manifest JSON/JSONL file
            audio_dir: Base directory for audio files
            **kwargs: Additional arguments for ASRDataset
            
        Returns:
            AI4BharatDataset instance
        """
        import json
        
        manifest_path = Path(manifest_path)
        if audio_dir:
            audio_dir = Path(audio_dir)
        
        audio_paths = []
        transcripts = []
        
        logger.info(f"Loading AI4Bharat dataset from {manifest_path}")
        
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                
                # Get audio path
                audio_path = data.get("audio_filepath") or data.get("audio")
                if audio_dir:
                    audio_path = audio_dir / audio_path
                else:
                    audio_path = Path(audio_path)
                
                # Get transcript
                transcript = data.get("text") or data.get("transcript")
                
                if audio_path.exists():
                    audio_paths.append(audio_path)
                    transcripts.append(transcript)
        
        logger.info(f"Loaded {len(audio_paths)} samples")
        
        return cls(audio_paths, transcripts, **kwargs)


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for DataLoader.
    
    Handles variable-length audio sequences by padding.
    
    Args:
        batch: List of dataset items
        
    Returns:
        Batched dictionary
    """
    # Get max audio length in batch
    max_length = max(len(item["audio"]) for item in batch)
    
    # Pad audio
    padded_audio = []
    audio_lengths = []
    
    for item in batch:
        audio = item["audio"]
        audio_lengths.append(len(audio))
        
        # Pad
        if len(audio) < max_length:
            padding = max_length - len(audio)
            audio = np.pad(audio, (0, padding), mode="constant")
        
        padded_audio.append(audio)
    
    # Convert to tensors
    audio_tensor = torch.from_numpy(np.stack(padded_audio)).float()
    length_tensor = torch.tensor(audio_lengths)
    
    # Collect transcripts and paths
    transcripts = [item["transcript"] for item in batch]
    audio_paths = [item["audio_path"] for item in batch]
    
    return {
        "audio": audio_tensor,
        "audio_lengths": length_tensor,
        "transcripts": transcripts,
        "audio_paths": audio_paths,
        "sr": batch[0]["sr"],
    }


def get_dataset(
    dataset_type: str,
    dataset_path: Union[str, Path],
    audio_dir: Optional[Union[str, Path]] = None,
    split: str = "train",
    **kwargs: Any,
) -> ASRDataset:
    """
    Factory function to load datasets.
    
    Args:
        dataset_type: Dataset type ('common_voice', 'ai4bharat', 'custom')
        dataset_path: Path to dataset manifest/TSV
        audio_dir: Base directory for audio files
        split: Dataset split
        **kwargs: Additional arguments
        
    Returns:
        ASRDataset instance
        
    Raises:
        ValueError: If dataset type is not supported
    """
    dataset_type = dataset_type.lower()
    
    if dataset_type == "common_voice":
        return CommonVoiceDataset.from_tsv(
            dataset_path,
            audio_dir=audio_dir or Path(dataset_path).parent / "clips",
            split=split,
            **kwargs,
        )
    elif dataset_type == "ai4bharat":
        return AI4BharatDataset.from_manifest(
            dataset_path,
            audio_dir=audio_dir,
            **kwargs,
        )
    elif dataset_type == "custom":
        # For custom datasets, expect dataset_path to be a directory
        # containing audio files and a transcripts.txt file
        raise NotImplementedError("Custom dataset loading not yet implemented")
    else:
        raise ValueError(
            f"Unsupported dataset type: {dataset_type}. "
            f"Supported: common_voice, ai4bharat, custom"
        )

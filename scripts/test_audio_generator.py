"""Generate a simple test audio file for testing."""
import numpy as np
import soundfile as sf

# Generate a simple 1-second sine wave (440 Hz - A note)
sample_rate = 16000
duration = 1.0
frequency = 440

t = np.linspace(0, duration, int(sample_rate * duration))
audio = 0.3 * np.sin(2 * np.pi * frequency * t)

# Save as WAV file
sf.write('test_audio.wav', audio, sample_rate)
print(f"✅ Created test_audio.wav ({duration}s, {sample_rate}Hz)")
print("   This is a simple sine wave for testing the audio pipeline.")
print("   For real Hindi transcription, use actual Hindi speech audio.")

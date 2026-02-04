/**
 * IndicSTT - Microphone Recorder Module
 * Handles microphone recording and audio processing
 */

// Recorder state
let mediaStream = null;
let audioContext = null;
let analyser = null;
let animationId = null;
let isRecording = false;

document.addEventListener('DOMContentLoaded', function() {
    initializeRecorder();
});

/**
 * Initialize recorder functionality
 */
function initializeRecorder() {
    const startBtn = document.getElementById('startRecording');
    const stopBtn = document.getElementById('stopRecording');
    const copyBtn = document.getElementById('copyTranscript');
    const downloadBtn = document.getElementById('downloadTranscript');
    
    if (startBtn) {
        startBtn.addEventListener('click', startRecording);
    }
    
    if (stopBtn) {
        stopBtn.addEventListener('click', stopRecording);
    }
    
    if (copyBtn) {
        copyBtn.addEventListener('click', copyTranscription);
    }
    
    if (downloadBtn) {
        downloadBtn.addEventListener('click', downloadTranscription);
    }
}

/**
 * Start microphone recording
 */
async function startRecording() {
    try {
        // Request microphone access
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                sampleRate: 16000,
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            }
        });
        
        // Setup audio context for visualization
        audioContext = new AudioContext({ sampleRate: 16000 });
        const source = audioContext.createMediaStreamSource(mediaStream);
        
        // Create analyser for visualization
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 2048;
        source.connect(analyser);
        
        // Get language selection
        const language = document.getElementById('recordLanguage').value;
        
        // Connect to WebSocket for streaming transcription
        window.IndicSTT.Recorder = {
            language: language,
            finalTranscript: ''
        };
        
        // Start WebSocket connection
        if (window.IndicSTT.WebSocket) {
            window.IndicSTT.WebSocket.connect(language, handleStreamResult);
            
            // Start sending audio chunks
            startAudioCapture();
        }
        
        // Update UI
        isRecording = true;
        document.getElementById('startRecording').disabled = true;
        document.getElementById('stopRecording').disabled = false;
        document.getElementById('startRecording').classList.add('recording');
        document.getElementById('recordingStatus').textContent = '🔴 Recording...';
        document.getElementById('recordingStatus').classList.add('active');
        
        // Start visualization
        visualizeAudio();
        
        // Hide result box, clear previous results
        window.IndicSTT.hideResult('recordResultBox');
        window.IndicSTT.hideError('recordErrorBox');
        document.getElementById('partialResults').textContent = 'Listening...';
        document.getElementById('recordTranscriptionText').textContent = '';
        
    } catch (error) {
        console.error('Microphone error:', error);
        let errorMessage = 'Failed to access microphone. ';
        
        if (error.name === 'NotAllowedError') {
            errorMessage += 'Please allow microphone access.';
        } else if (error.name === 'NotFoundError') {
            errorMessage += 'No microphone found.';
        } else {
            errorMessage += error.message;
        }
        
        window.IndicSTT.showError('recordErrorBox', errorMessage);
    }
}

/**
 * Start capturing audio and sending to WebSocket
 */
function startAudioCapture() {
    const source = audioContext.createMediaStreamSource(mediaStream);
    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    
    processor.onaudioprocess = (e) => {
        if (!isRecording) return;
        
        const audioData = e.inputBuffer.getChannelData(0);
        
        // Convert Float32Array to Int16Array for sending
        const int16Array = new Int16Array(audioData.length);
        for (let i = 0; i < audioData.length; i++) {
            const s = Math.max(-1, Math.min(1, audioData[i]));
            int16Array[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
        }
        
        // Send to WebSocket
        if (window.IndicSTT.WebSocket && window.IndicSTT.WebSocket.isConnected()) {
            window.IndicSTT.WebSocket.sendAudio(int16Array.buffer);
        }
    };
    
    source.connect(processor);
    processor.connect(audioContext.destination);
    
    // Store for cleanup
    window.IndicSTT.Recorder.processor = processor;
}

/**
 * Stop recording
 */
function stopRecording() {
    isRecording = false;
    
    // Stop media tracks
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    
    // Stop audio processing
    if (window.IndicSTT.Recorder && window.IndicSTT.Recorder.processor) {
        window.IndicSTT.Recorder.processor.disconnect();
    }
    
    // Close audio context
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
    
    // Stop visualization
    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }
    
    // Close WebSocket
    if (window.IndicSTT.WebSocket) {
        window.IndicSTT.WebSocket.disconnect();
    }
    
    // Update UI
    document.getElementById('startRecording').disabled = false;
    document.getElementById('stopRecording').disabled = true;
    document.getElementById('startRecording').classList.remove('recording');
    document.getElementById('recordingStatus').textContent = '';
    document.getElementById('recordingStatus').classList.remove('active');
    
    // Show final result if we have one
    const finalText = window.IndicSTT.Recorder?.finalTranscript || '';
    if (finalText) {
        document.getElementById('recordTranscriptionText').textContent = finalText;
        window.IndicSTT.showResult('recordResultBox');
    }
    
    // Clear partial results
    document.getElementById('partialResults').textContent = '';
}

/**
 * Handle streaming transcription result
 * @param {Object} result - Result from WebSocket
 */
function handleStreamResult(result) {
    if (result.type === 'partial') {
        // Show partial result
        document.getElementById('partialResults').textContent = result.text;
    } else if (result.type === 'final') {
        // Append to final transcript
        const currentFinal = window.IndicSTT.Recorder.finalTranscript || '';
        window.IndicSTT.Recorder.finalTranscript = currentFinal + ' ' + result.text;
        
        // Clear partial
        document.getElementById('partialResults').textContent = 'Listening...';
        
        // Update final display
        document.getElementById('recordTranscriptionText').textContent = 
            window.IndicSTT.Recorder.finalTranscript.trim();
    }
}

/**
 * Visualize audio waveform
 */
function visualizeAudio() {
    if (!analyser || !isRecording) return;
    
    const canvas = document.getElementById('audioVisualizer');
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    
    const WIDTH = canvas.width;
    const HEIGHT = canvas.height;
    
    function draw() {
        if (!isRecording) return;
        
        animationId = requestAnimationFrame(draw);
        
        analyser.getByteTimeDomainData(dataArray);
        
        ctx.fillStyle = '#f8f9fa';
        ctx.fillRect(0, 0, WIDTH, HEIGHT);
        
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#667eea';
        ctx.beginPath();
        
        const sliceWidth = WIDTH / bufferLength;
        let x = 0;
        
        for (let i = 0; i < bufferLength; i++) {
            const v = dataArray[i] / 128.0;
            const y = v * HEIGHT / 2;
            
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
            
            x += sliceWidth;
        }
        
        ctx.lineTo(WIDTH, HEIGHT / 2);
        ctx.stroke();
    }
    
    draw();
}

/**
 * Copy transcription to clipboard
 */
async function copyTranscription() {
    const text = document.getElementById('recordTranscriptionText').textContent;
    
    if (!text) {
        window.IndicSTT.showError('recordErrorBox', 'No transcription to copy');
        return;
    }
    
    const success = await window.IndicSTT.copyToClipboard(text);
    
    if (success) {
        // Visual feedback
        const btn = document.getElementById('copyTranscript');
        const originalText = btn.textContent;
        btn.textContent = '✓ Copied!';
        setTimeout(() => {
            btn.textContent = originalText;
        }, 2000);
    } else {
        window.IndicSTT.showError('recordErrorBox', 'Failed to copy to clipboard');
    }
}

/**
 * Download transcription as text file
 */
function downloadTranscription() {
    const text = document.getElementById('recordTranscriptionText').textContent;
    
    if (!text) {
        window.IndicSTT.showError('recordErrorBox', 'No transcription to download');
        return;
    }
    
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, -5);
    const filename = `transcript_${timestamp}.txt`;
    
    window.IndicSTT.downloadTextFile(text, filename);
}

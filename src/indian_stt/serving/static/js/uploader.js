/**
 * IndicSTT - File Upload Module
 * Handles file upload and URL transcription
 */

document.addEventListener('DOMContentLoaded', function() {
    initializeFileUpload();
    initializeURLUpload();
});

/**
 * Initialize file upload functionality
 */
function initializeFileUpload() {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    const uploadForm = document.getElementById('uploadForm');
    
    // Click to browse
    dropZone.addEventListener('click', () => fileInput.click());
    
    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            const file = e.target.files[0];
            handleFileSelected(file);
        }
    });
    
    // Drag and drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            handleFileSelected(e.dataTransfer.files[0]);
        }
    });
    
    // Form submission
    uploadForm.addEventListener('submit', handleUploadSubmit);
}

/**
 * Handle file selected
 * @param {File} file - Selected file
 */
function handleFileSelected(file) {
    const fileName = document.getElementById('fileName');
    
    // Validate file
    if (!window.IndicSTT.validateAudioFile(file)) {
        window.IndicSTT.showError('errorBox', 'Invalid file type. Please select an audio file.');
        return;
    }
    
    if (!window.IndicSTT.validateFileSize(file, 100)) {
        window.IndicSTT.showError('errorBox', 'File too large. Maximum size is 100MB.');
        return;
    }
    
    // Show file name
    fileName.textContent = '✓ ' + file.name;
    fileName.style.color = 'var(--primary-color)';
}

/**
 * Handle upload form submission
 * @param {Event} e - Submit event
 */
async function handleUploadSubmit(e) {
    e.preventDefault();
    
    const fileInput = document.getElementById('fileInput');
    const file = fileInput.files[0];
    
    if (!file) {
        window.IndicSTT.showError('errorBox', 'Please select an audio file');
        return;
    }
    
    // Get form data
    const formData = new FormData();
    formData.append('file', file);
    formData.append('language', document.getElementById('language').value);
    formData.append('beam_size', document.getElementById('beamSize').value);
    
    // Show loading, hide results/errors
    window.IndicSTT.showLoading('loading');
    window.IndicSTT.hideResult('resultBox');
    window.IndicSTT.hideError('errorBox');
    document.getElementById('submitBtn').disabled = true;
    
    try {
        const response = await fetch('/v1/transcribe/file', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Transcription failed');
        }
        
        const result = await response.json();
        displayUploadResult(result);
        
    } catch (error) {
        console.error('Upload error:', error);
        window.IndicSTT.showError('errorBox', 'Error: ' + error.message);
    } finally {
        window.IndicSTT.hideLoading('loading');
        document.getElementById('submitBtn').disabled = false;
    }
}

/**
 * Display upload transcription result
 * @param {Object} result - Transcription result
 */
function displayUploadResult(result) {
    // Set transcription text
    document.getElementById('transcriptionText').textContent = result.text;
    
    // Set metadata
    document.getElementById('resultLang').textContent = result.language;
    document.getElementById('resultDuration').textContent = 
        window.IndicSTT.formatDuration(result.duration);
    document.getElementById('resultProcessing').textContent = 
        result.processing_time.toFixed(2) + 's';
    
    // Calculate and display RTF
    const rtf = window.IndicSTT.calculateRTF(result.processing_time, result.duration);
    document.getElementById('resultRTF').textContent = rtf.toFixed(2) + 'x';
    
    // Show result box
    window.IndicSTT.showResult('resultBox');
}

/**
 * Initialize URL upload functionality
 */
function initializeURLUpload() {
    const urlForm = document.getElementById('urlForm');
    urlForm.addEventListener('submit', handleURLSubmit);
}

/**
 * Handle URL form submission
 * @param {Event} e - Submit event
 */
async function handleURLSubmit(e) {
    e.preventDefault();
    
    const url = document.getElementById('audioUrl').value;
    const language = document.getElementById('urlLanguage').value;
    
    if (!url) {
        window.IndicSTT.showError('urlErrorBox', 'Please enter a URL');
        return;
    }
    
    // Show loading
    window.IndicSTT.showLoading('urlLoading');
    window.IndicSTT.hideResult('urlResultBox');
    window.IndicSTT.hideError('urlErrorBox');
    
    try {
        const response = await fetch('/v1/transcribe/url', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                url: url,
                language: language,
                beam_size: 5
            })
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Transcription failed');
        }
        
        const result = await response.json();
        displayURLResult(result);
        
    } catch (error) {
        console.error('URL error:', error);
        window.IndicSTT.showError('urlErrorBox', 'Error: ' + error.message);
    } finally {
        window.IndicSTT.hideLoading('urlLoading');
    }
}

/**
 * Display URL transcription result
 * @param {Object} result - Transcription result
 */
function displayURLResult(result) {
    // Set transcription text
    document.getElementById('urlTranscriptionText').textContent = result.text;
    
    // Set metadata
    document.getElementById('urlResultLang').textContent = result.language;
    document.getElementById('urlResultDuration').textContent = 
        window.IndicSTT.formatDuration(result.duration);
    document.getElementById('urlResultProcessing').textContent = 
        result.processing_time.toFixed(2) + 's';
    
    // Show result box
    window.IndicSTT.showResult('urlResultBox');
}

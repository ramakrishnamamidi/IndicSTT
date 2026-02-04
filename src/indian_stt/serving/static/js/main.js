/**
 * IndicSTT - Main JavaScript
 * Core UI functionality and tab management
 */

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', function() {
    initializeTabs();
    console.log('IndicSTT UI initialized');
});

/**
 * Initialize tab switching functionality
 */
function initializeTabs() {
    const tabs = document.querySelectorAll('.nav-tab');
    
    tabs.forEach(tab => {
        tab.addEventListener('click', function() {
            const tabName = this.getAttribute('data-tab');
            switchTab(tabName);
        });
    });
}

/**
 * Switch between tabs
 * @param {string} tabName - Name of the tab to switch to
 */
function switchTab(tabName) {
    // Remove active class from all tabs and content
    document.querySelectorAll('.nav-tab').forEach(tab => {
        tab.classList.remove('active');
    });
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    
    // Add active class to selected tab and content
    const selectedTab = document.querySelector(`[data-tab="${tabName}"]`);
    const selectedContent = document.getElementById(`${tabName}-tab`);
    
    if (selectedTab && selectedContent) {
        selectedTab.classList.add('active');
        selectedContent.classList.add('active');
    }
}

/**
 * Show loading indicator
 * @param {string} loadingId - ID of the loading element
 */
function showLoading(loadingId) {
    const loading = document.getElementById(loadingId);
    if (loading) {
        loading.classList.add('show');
    }
}

/**
 * Hide loading indicator
 * @param {string} loadingId - ID of the loading element
 */
function hideLoading(loadingId) {
    const loading = document.getElementById(loadingId);
    if (loading) {
        loading.classList.remove('show');
    }
}

/**
 * Show result box
 * @param {string} resultId - ID of the result element
 */
function showResult(resultId) {
    const result = document.getElementById(resultId);
    if (result) {
        result.classList.add('show');
    }
}

/**
 * Hide result box
 * @param {string} resultId - ID of the result element
 */
function hideResult(resultId) {
    const result = document.getElementById(resultId);
    if (result) {
        result.classList.remove('show');
    }
}

/**
 * Show error message
 * @param {string} errorId - ID of the error element
 * @param {string} message - Error message to display
 */
function showError(errorId, message) {
    const errorBox = document.getElementById(errorId);
    if (errorBox) {
        errorBox.textContent = message;
        errorBox.classList.add('show');
        
        // Auto-hide after 5 seconds
        setTimeout(() => {
            errorBox.classList.remove('show');
        }, 5000);
    }
}

/**
 * Hide error message
 * @param {string} errorId - ID of the error element
 */
function hideError(errorId) {
    const errorBox = document.getElementById(errorId);
    if (errorBox) {
        errorBox.classList.remove('show');
    }
}

/**
 * Format duration in seconds to readable string
 * @param {number} seconds - Duration in seconds
 * @returns {string} Formatted duration
 */
function formatDuration(seconds) {
    if (seconds < 60) {
        return seconds.toFixed(2) + 's';
    }
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}m ${remainingSeconds.toFixed(0)}s`;
}

/**
 * Calculate Real-Time Factor
 * @param {number} processingTime - Processing time in seconds
 * @param {number} audioDuration - Audio duration in seconds
 * @returns {number} RTF value
 */
function calculateRTF(processingTime, audioDuration) {
    if (audioDuration === 0) return 0;
    return processingTime / audioDuration;
}

/**
 * Copy text to clipboard
 * @param {string} text - Text to copy
 * @returns {Promise<boolean>} Success status
 */
async function copyToClipboard(text) {
    try {
        await navigator.clipboard.writeText(text);
        return true;
    } catch (err) {
        console.error('Failed to copy:', err);
        return false;
    }
}

/**
 * Download text as file
 * @param {string} text - Text content
 * @param {string} filename - Filename
 */
function downloadTextFile(text, filename = 'transcript.txt') {
    const blob = new Blob([text], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

/**
 * Validate file size
 * @param {File} file - File to validate
 * @param {number} maxSizeMB - Maximum size in MB
 * @returns {boolean} Is valid
 */
function validateFileSize(file, maxSizeMB = 100) {
    const maxSizeBytes = maxSizeMB * 1024 * 1024;
    return file.size <= maxSizeBytes;
}

/**
 * Validate audio file type
 * @param {File} file - File to validate
 * @returns {boolean} Is valid audio file
 */
function validateAudioFile(file) {
    const validTypes = [
        'audio/wav',
        'audio/wave',
        'audio/x-wav',
        'audio/mpeg',
        'audio/mp3',
        'audio/mp4',
        'audio/m4a',
        'audio/flac',
        'audio/ogg',
        'audio/x-m4a'
    ];
    return validTypes.includes(file.type) || 
           file.name.match(/\.(wav|mp3|m4a|flac|ogg)$/i);
}

// Export functions for use in other modules
window.IndicSTT = {
    switchTab,
    showLoading,
    hideLoading,
    showResult,
    hideResult,
    showError,
    hideError,
    formatDuration,
    calculateRTF,
    copyToClipboard,
    downloadTextFile,
    validateFileSize,
    validateAudioFile
};

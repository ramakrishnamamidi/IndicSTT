/**
 * IndicSTT - WebSocket Module
 * Handles WebSocket connection for streaming transcription
 */

// WebSocket state
let ws = null;
let resultCallback = null;

// Initialize WebSocket module
window.IndicSTT = window.IndicSTT || {};
window.IndicSTT.WebSocket = {
    connect,
    disconnect,
    sendAudio,
    isConnected
};

/**
 * Connect to WebSocket server
 * @param {string} language - Language code
 * @param {Function} callback - Callback for results
 */
function connect(language = '', callback = null) {
    resultCallback = callback;
    
    // Determine WebSocket URL (ws:// or wss://)
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/v1/stream`;
    
    console.log('Connecting to WebSocket:', wsUrl);
    
    try {
        ws = new WebSocket(wsUrl);
        
        ws.onopen = () => {
            console.log('WebSocket connected');
            
            // Send initial configuration
            const config = {
                type: 'config',
                language: language || 'hi',
                model: null
            };
            
            ws.send(JSON.stringify(config));
        };
        
        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                console.log('Received:', data);
                
                if (resultCallback) {
                    resultCallback(data);
                }
            } catch (error) {
                console.error('Error parsing message:', error);
            }
        };
        
        ws.onerror = (error) => {
            console.error('WebSocket error:', error);
            
            if (resultCallback) {
                resultCallback({
                    type: 'error',
                    message: 'WebSocket connection error'
                });
            }
        };
        
        ws.onclose = () => {
            console.log('WebSocket closed');
            ws = null;
        };
        
    } catch (error) {
        console.error('Failed to create WebSocket:', error);
    }
}

/**
 * Disconnect from WebSocket
 */
function disconnect() {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.close();
        ws = null;
    }
}

/**
 * Send audio data to server
 * @param {ArrayBuffer} audioData - Audio data to send
 */
function sendAudio(audioData) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        try {
            ws.send(audioData);
        } catch (error) {
            console.error('Error sending audio:', error);
        }
    }
}

/**
 * Check if WebSocket is connected
 * @returns {boolean} Connection status
 */
function isConnected() {
    return ws !== null && ws.readyState === WebSocket.OPEN;
}

#!/bin/bash
# Script to run the API server

set -e

# Default configuration
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"
RELOAD="${RELOAD:-false}"

echo "Starting Indian STT API server..."
echo "Host: $HOST"
echo "Port: $PORT"
echo "Workers: $WORKERS"

# Build command
CMD="indian-stt serve --host $HOST --port $PORT --workers $WORKERS"

if [ "$RELOAD" = "true" ]; then
    CMD="$CMD --reload"
    echo "Reload: enabled (development mode)"
fi

# Run server
exec $CMD

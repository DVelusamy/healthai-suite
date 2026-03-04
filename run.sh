#!/usr/bin/env bash
set -e

echo "Starting HealthAI Suite..."

# Load environment variables if env_var file exists
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/env_var" ]; then
    set -a
    source "$SCRIPT_DIR/env_var"
    set +a
fi

# Start FastAPI in the background
echo "  [1/2] Starting FastAPI on :${PORT:-8000}"
python -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}" &
API_PID=$!

# Wait for the API to be ready
for i in $(seq 1 30); do
    if curl -sf "http://localhost:${PORT:-8000}/health" > /dev/null 2>&1; then
        echo "  [1/2] FastAPI is ready"
        break
    fi
    sleep 2
done

# Start Streamlit
echo "  [2/2] Starting Streamlit on :8501"
streamlit run streamlit_app/Home.py \
    --server.port 8501 \
    --server.headless true &
ST_PID=$!

echo ""
echo "HealthAI Suite is running:"
echo "  API:       http://localhost:${PORT:-8000}  (docs: http://localhost:${PORT:-8000}/docs)"
echo "  Dashboard: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop."

trap "kill $API_PID $ST_PID 2>/dev/null; exit 0" INT TERM
wait

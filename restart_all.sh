#!/usr/bin/env bash
set -e
echo "Restarting HealthAI Suite..."
docker-compose restart
echo "Restarted."
echo ""
echo "Services:"
echo "  API:       http://localhost:8000"
echo "  Dashboard: http://localhost:8501"

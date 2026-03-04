#!/usr/bin/env bash
set -e
echo "Starting HealthAI Suite (Docker)..."
docker-compose up -d
echo ""
echo "Services:"
echo "  API:       http://localhost:8000"
echo "  Dashboard: http://localhost:8501"
echo ""
echo "Logs: docker-compose logs -f"

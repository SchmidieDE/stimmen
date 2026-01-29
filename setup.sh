#!/bin/bash
set -e

echo "=== Stimmen Setup für RunPod ==="

# NVIDIA Docker Runtime check
if ! command -v nvidia-smi &> /dev/null; then
    echo "WARNUNG: nvidia-smi nicht gefunden. GPU möglicherweise nicht verfügbar."
fi

nvidia-smi || true

# Docker + Compose check
if ! command -v docker &> /dev/null; then
    echo "Docker installieren..."
    curl -fsSL https://get.docker.com | sh
fi

if ! docker compose version &> /dev/null; then
    echo "Docker Compose Plugin installieren..."
    apt-get update && apt-get install -y docker-compose-plugin
fi

# NVIDIA Container Toolkit check
if ! dpkg -l | grep -q nvidia-container-toolkit; then
    echo "NVIDIA Container Toolkit installieren..."
    distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L "https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list" | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update && apt-get install -y nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
fi

echo ""
echo "=== Baue und starte Container ==="
docker compose up --build -d

echo ""
echo "=== Fertig! ==="
echo "API läuft auf http://localhost:8000"
echo "Logs: docker compose logs -f"
echo ""
echo "Test:"
echo "  curl http://localhost:8000/health"
echo "  curl -X POST http://localhost:8000/persona -H 'Content-Type: application/json' -d '{\"prompt\": \"Hello\"}'"
echo "  curl -X POST http://localhost:8000/tts -H 'Content-Type: application/json' -d '{\"text\": \"Hallo\"}' -o test.wav"

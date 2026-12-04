#!/usr/bin/env bash
# Sets up the GPU's MIG instances and starts the containers on them: the ASR and video services
# share the 1g instance, the LLM extraction service gets the 2g one (docker-compose.yml).
# Run it again after a reboot: the instances, and so their UUIDs, are made anew.
set -euo pipefail
cd "$(dirname "$0")"

systemctl isolate multi-user.target
nvidia-smi -pm 1
nvidia-smi -mig 1

# Only when there are none yet, so running the script again doesn't add more.
if ! nvidia-smi -L | grep -q 'MIG '; then
    nvidia-smi mig -cgi 83 -C   # 2g
    nvidia-smi mig -cgi 78 -C   # 1g
fi

MIG_2G=$(nvidia-smi -L | grep -oP 'MIG 2g\.\S+.*UUID: \KMIG-[0-9a-f-]+')
MIG_1G=$(nvidia-smi -L | grep -oP 'MIG 1g\.\S+.*UUID: \KMIG-[0-9a-f-]+')
echo "MIG 1g: $MIG_1G (asr_service, video_service)"
echo "MIG 2g: $MIG_2G (llm_extraction_service)"

export MIG_1G MIG_2G
docker compose up -d "$@"

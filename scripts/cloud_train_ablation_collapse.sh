#!/usr/bin/env bash
# ==============================================================================
# Convenience wrapper for `naive_all` unconditional step-penalty ablation
# ==============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REWARD_MODE="naive_all" bash "${SCRIPT_DIR}/cloud_run_reward_ablation.sh"

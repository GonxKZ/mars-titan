#!/usr/bin/env bash
# ==============================================================================
# MARS-TITAN V15 — Lanzador de Producción Blackwell (DGX Spark & Google Cloud)
# ------------------------------------------------------------------------------
# Soporta:
#   - NVIDIA DGX Spark (GB10, Blackwell sm_121, memoria unificada <= 117.0 GiB)
#   - Google Cloud 1x NVIDIA RTX PRO 6000 (Blackwell sm_120, 96 GiB GDDR7)
#   - Google Cloud 2x NVIDIA RTX PRO 6000 (Blackwell sm_120, 192 GiB GDDR7)
#
# Delega en el motor canónico de dimensionado dinámico DS1/DS2 manteniendo
# retrocompatibilidad total con las suites de pruebas existentes.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/launch_v15_cloud_and_colab_autosize.sh" "$@"

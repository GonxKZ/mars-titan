# `scripts/` — Puntos de Entrada Operativos, Datasets Bitemporales y Entrenamiento V15

Este directorio reúne exclusivamente los puntos de entrada ejecutables (`uv run python scripts/<script>.py`) para construir y auditar los **`2` datasets bitemporales (`DS1` 1926–2026 y `DS2` 2000–2026)**, verificar la higiene estructural del repositorio, entrenar y certificar las **`5` familias canónicas (`F1–F5`)** en **`IEEE-754 FP32` estricto (`#1934`)**, orquestar nodos GPU (`RTX PRO 6000 sm_120` en nodos `G4` y `DGX Spark GB10 sm_121`) y servir el observatorio web estático.

> **Estado científico actual:** **`0` entrenamientos predictivos de la campaña MARS-TITAN V15 han sido ejecutados aún** y el tramo fuera de muestra `Mode B` (`>= 2024-01-01T00:00:00Z`) permanece `100 %` sellado. Toda la lógica reutilizable reside en [`../src/mars_titan/`](../src/mars_titan/__init__.py) y [`../src/mars_titan/v15/`](../src/mars_titan/v15/__init__.py).

---

## 1. Pipeline Canónico MARS-TITAN V15 (Datos Bitemporales, Auditoría y `5` Familias)

| Script | Propósito Técnico | Documentación / Reporte Asociado |
|---|---|---|
| [`train_and_certify_5families_fp32.py`](train_and_certify_5families_fp32.py) | Entrenador y certificador canónico V15 para las **`5` familias (`F1–F5`)** bajo guardia estricta IEEE `FP32` (`#1934`), aislamiento `FM-8` por sesión (`128` cubetas, `0.000e+00` fuga) y sello unidireccional `Mode A` / `Mode B`. | [`../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md`](../docs/research/v15_wave3_architectural_innovations_and_invariants_dossier_es.md) |
| [`run_wave3c_5family_mastery_campaign.py`](run_wave3c_5family_mastery_campaign.py) | Ejecutor independiente de campaña Wave 3C (`SCR-V15`, `ORTHO-3L`, `FP-CAL-V2`, `.v15b` y `AutoSize-V15`) para las `5` familias en `Mode A`. | [`../src/mars_titan/v15/campaigns/mode_a_campaign_runtime.py`](../src/mars_titan/v15/campaigns/mode_a_campaign_runtime.py) |
| [`run_wave3d_5family_mastery_campaign.py`](run_wave3d_5family_mastery_campaign.py) | Ejecutor pareado Wave 3D (`ANTES/DESPUÉS` con `0-ULP` apagado y `5/5` paquetes independientes `#419`) con verificación criptográfica SHA-256. | [`../src/mars_titan/v15/campaigns/registry.py`](../src/mars_titan/v15/campaigns/registry.py) |
| [`run_wave3e_wave4_wave4b_real_oos_eval.py`](run_wave3e_wave4_wave4b_real_oos_eval.py) | Evaluador OOS real (`Mode A`) de calibración SFT Wave 3E + simulador nativo `C++20 0-Femto` Wave 4 + Deep RL multi-dominio Wave 4B. | [`../native/README.md`](../native/README.md) |
| [`run_wave3f_5family_predictive_breakthrough_campaign.py`](run_wave3f_5family_predictive_breakthrough_campaign.py) | Ejecutor pareado Wave 3F (`HAR-YZ/GK`, `CRPS` Gasthaus, `1/sigma^2` EB, `Tier-A` señales y optimizadores disjuntos) con sellado criptográfico SHA-256. | [`../src/mars_titan/v15/stats/wave3f_vol_crps_eb_mtl_core.py`](../src/mars_titan/v15/stats/wave3f_vol_crps_eb_mtl_core.py) |
| [`v15_wave2_encyclopedia_builder.py`](v15_wave2_encyclopedia_builder.py) | Constructor enciclopédico Wave-2/Wave-3 (`43,892` reparaciones reversibles `binary64`, alineación causal Vie+Sáb+Dom→Lunes, retardos `PIT` empíricos y `927` features ortogonales `FP64` en `29` Parquets ZSTD). | [`../reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md`](../reports/v15_wave2_encyclopedic_data_audit_and_enrichment.md) |
| [`v15_complete_2datasets_encyclopedia.py`](v15_complete_2datasets_encyclopedia.py) | Ensamblador y verificador integral de las dos ediciones autónomas sin enlaces simbólicos: `DS1` (*Century* `1926→HOY`) y `DS2` (*Modern Multimodal* `2000→HOY`). | [`../reports/v15_2datasets_encyclopedic_bible.md`](../reports/v15_2datasets_encyclopedic_bible.md) |
| [`v15_materialize_purified_dataset.py`](v15_materialize_purified_dataset.py) | Materialización purificada con máscaras tri-estado `EraTag ∈ {-1, 0, +1}` (`0` celdas `NaN` activas) y libro contable de reparación bit-exacta. | [`../reports/v15_purified_dataset_repair_ledger.md`](../reports/v15_purified_dataset_repair_ledger.md) |
| [`v15_full_dataset_census_and_overlay.py`](v15_full_dataset_census_and_overlay.py) | Censo completo en *streaming* de cobertura temporal, activos deslistados y superposiciones causales `1926–2026`. | [`../reports/v15_full_dataset_1926_2026_audit.md`](../reports/v15_full_dataset_1926_2026_audit.md) |
| [`v15_rescue_1m_intraday_layer.py`](v15_rescue_1m_intraday_layer.py) | Rescate y verificación bit a bit de barras intradía de `1` minuto (`3,932,326,404` barras auditadas con `DIFF=0` y prefijos causales sin fuga de cierre). | [`../reports/v15_intraday_1m_rescue_report.md`](../reports/v15_intraday_1m_rescue_report.md) |
| [`v15_harvest_clean_real_data.py`](v15_harvest_clean_real_data.py) | Ingesta limpia de fuentes públicas primarias con validación ASCII estricta anti-SSRF RFC 3490 y escritura atómica POSIX con SHA-256. | [`../reports/v15_all_data_sources_precision_audit.md`](../reports/v15_all_data_sources_precision_audit.md) |
| [`v15_harvest_high_density_sources.py`](v15_harvest_high_density_sources.py) | Cosecha y normalización `PIT` de fuentes públicas macro, factoriales y fundamentales de alta densidad. | [`../reports/v15_high_density_sources_audit.md`](../reports/v15_high_density_sources_audit.md) |

---

## 2. Verificación del Repositorio y Observatorio Web Estático

| Script | Propósito Técnico | Documentación Asociada |
|---|---|---|
| [`check_repository.py`](check_repository.py) | Auditoría rápida de contratos de árbol, higiene de ficheros y políticas del repositorio (`make check`). | [`../CONTRIBUTING.md`](../CONTRIBUTING.md) |
| [`serve_observatory.py`](serve_observatory.py) | Servidor HTTP local con cabeceras CSP estrictas `'self'` para inspeccionar [`../site/`](../site/README.md) exactamente igual que en GitHub Pages. | [`../site/README.md`](../site/README.md) |
| [`reference_library.py`](reference_library.py) | Utilidad de consulta e inventario de referencias bibliográficas y controles registrados del proyecto. | [`../docs/research/library-review.md`](../docs/research/library-review.md) |
| [`v15_live_tui_monitor.py`](v15_live_tui_monitor.py) | Monitor TUI local fuera de proceso (`0.0 %` sobrecarga GPU) para trazas JSONL y SQLite (`make monitor`). | [`../src/mars_titan/ops/v15_live_tui_monitor.py`](../src/mars_titan/ops/v15_live_tui_monitor.py) |

---

## 3. Orquestación de Flota GPU (`AMD EPYC G4 + RTX PRO 6000` y `DGX Spark GB10`)

| Script | Propósito Técnico | Runbook / Configuración |
|---|---|---|
| [`colab_rtx_pro_6000_relay_orchestrator.py`](colab_rtx_pro_6000_relay_orchestrator.py) | Orquestador de sesiones con relevo limpio y checkpoints verificados sobre nodos `RTX PRO 6000 Blackwell (96 GB, sm_120)`. | [`../docs/research/colab_mcp_rtx_pro_6000_runbook.md`](../docs/research/colab_mcp_rtx_pro_6000_runbook.md) |
| [`launch_colab_rtx_pro_6000_mps.sh`](launch_colab_rtx_pro_6000_mps.sh) | Arranque con particionamiento MPS y perfil hardware estricto `FP32` para `RTX PRO 6000`. | [`../configs/hardware/rtx_pro_6000_96gb_fp32_strict.json`](../configs/hardware/rtx_pro_6000_96gb_fp32_strict.json) |
| [`colab_g4_relay_watcher_v13.py`](colab_g4_relay_watcher_v13.py) | Vigilante automático de ventanas de adquisición, cupo CCU y restauración de checkpoints en nodos `G4` (`AMD EPYC` + `Blackwell`). | [`../docs/research/colab_g4_v13_runbook.md`](../docs/research/colab_g4_v13_runbook.md) |
| [`colab_g4_bootstrap_v13.sh`](colab_g4_bootstrap_v13.sh) | Script de aprovisionamiento reproducible de nodo `G4` (`uv`, paquetes zstd verificados por SHA-256 y banderas IEEE `FP32`). | [`../docs/research/colab_g4_v13_runbook.md`](../docs/research/colab_g4_v13_runbook.md) |
| [`make_colab_g4_notebooks_v13.py`](make_colab_g4_notebooks_v13.py) | Generador determinista de cuadernos lanzadores para sesiones `G4`. | [`../docs/research/colab_g4_v13_runbook.md`](../docs/research/colab_g4_v13_runbook.md) |
| [`sync_and_classify_v14_drive.py`](sync_and_classify_v14_drive.py) | Sincronización y clasificación *fail-closed* con verificación SHA-256 de artefactos archivados. | [`../docs/research/mmarrs_experiment_memory.md`](../docs/research/mmarrs_experiment_memory.md) |

---

## 4. Constructores y Ejecutores Históricos Conservados por Reproducibilidad (`V8–V14`)

Conservados en solo lectura para reproducir trazas archivadas en [`../docs/research/traces/`](../docs/research/mmarrs_experiment_memory.md) y contrastes previos al cierre V15:

- **Construcción de paneles previos (`V8–V14`):** [`build_master_multimodal_dataset_v8.py`](build_master_multimodal_dataset_v8.py), [`build_master_multimodal_dataset_v9.py`](build_master_multimodal_dataset_v9.py), [`build_master_multimodal_dataset_v10.py`](build_master_multimodal_dataset_v10.py), [`build_two_complete_datasets_v10.py`](build_two_complete_datasets_v10.py), [`enrich_full_dataset_d3.py`](enrich_full_dataset_d3.py), [`materialize_intraday_10tf_v13.py`](materialize_intraday_10tf_v13.py), [`pack_dataset_bundles_v13.py`](pack_dataset_bundles_v13.py), [`build_modern_panel_v14.py`](build_modern_panel_v14.py) y [`merge_crypto_into_v14.py`](merge_crypto_into_v14.py).
- **Campañas experimentales previas en `FP32` (`Waves 6–13` / `DGX`):** [`full_dataset_autosize_hpo_fp32.py`](full_dataset_autosize_hpo_fp32.py), [`run_wave6_f5_sandbox_fp32.py`](run_wave6_f5_sandbox_fp32.py), [`run_wave7_noise_and_variants_gpu_fp32.py`](run_wave7_noise_and_variants_gpu_fp32.py), [`run_wave11_apex_vs_external_sota_gpu_fp32.py`](run_wave11_apex_vs_external_sota_gpu_fp32.py), [`run_v12_pareto_arena_and_gpu_train_fp32.py`](run_v12_pareto_arena_and_gpu_train_fp32.py), [`run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py`](run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py), [`run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py`](run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py), [`run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py`](run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py), [`run_dgx_500m_1b_all_sessions_fp32.py`](run_dgx_500m_1b_all_sessions_fp32.py), [`run_dgx_10h_full_dataset_large_models_fp32.py`](run_dgx_10h_full_dataset_large_models_fp32.py), [`run_family_campaign_v13_fp32.py`](run_family_campaign_v13_fp32.py), [`run_rivals_v13_fp32.py`](run_rivals_v13_fp32.py) y [`run_master_38metrics_9robustness_v13_fp32.py`](run_master_38metrics_9robustness_v13_fp32.py).

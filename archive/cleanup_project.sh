#!/usr/bin/env bash
# Moves everything that the current project does not use into archive/. Deletes nothing. Does not push.
#   bash archive/cleanup_project.sh
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; export PYTHONPATH=.
branch=$(git branch --show-current)
[ "$branch" = corrected-stage2 ] || git checkout corrected-stage2 2>/dev/null || git checkout -b corrected-stage2
if ! git rev-parse -q --verify refs/tags/before-cleanup >/dev/null; then
  git add -A; git diff --cached --quiet || git commit -q -m "Corrected PAGNN Stage 2, paper version, VoD pipeline, evaluation"
  git tag before-cleanup
fi
move() { # move <target folder> <files...>
  local to="$1"; shift; mkdir -p "$to"
  for f in "$@"; do
    [ -e "$f" ] || continue
    if git ls-files --error-unmatch "$f" >/dev/null 2>&1; then git mv "$f" "$to/"; else mv "$f" "$to/"; fi
    echo "  $f -> $to/"
  done
}
[ -d scripts/archive ] && git mv scripts/archive archive/scripts_prototype && echo "  scripts/archive -> archive/scripts_prototype"
move archive/scripts scripts/{analyse_rgd_thresholds,audit_reflection_attention,evaluate_pagnn_ablation,export_pagnn_cluster_predictions,finalise_pagnn_rgd_analysis,finalise_rgd_multiseed,preflight_pagnn_paper_stage2,run_rgd_stage2_alpha_experiment,write_rgd_final_report,diagnose_ghost_funnel,run_vod_pipeline}.py scripts/{wait_and_finalise_rgd,run_rgd_multiseed,run_rgd_improvement}.sh
move archive/src/geometry src/geometry/{mirror,reflectors,vod_reflectors,vod_wall_reflectors}.py
move archive/src/graph src/graph/{object_graph,reflection_graph}.py
move archive/src/models src/models/{pagnn_stage1,pagnn_stage2}.py
move archive/src src/metrics.py
move archive/tests tests/test_geometry.py
move archive/docs docs/{rgd_final_results,rgd_inference_ablation,rgd_seed42_results,DEVELOPMENT_WORKFLOW,LAB_ENVIRONMENT_CHECKLIST}.md docs/{radar_ghost_dataset_audit,radar_ghost_hdf5_audit}.txt
move archive/results rgd_completed_three_seed_artifacts.tar.gz outputs/final_project_results
move archive/results/vod outputs/vod/vod_full_pipeline_summary.json
move outputs/archive_local outputs/{pagnn_cpu_smoke_5epoch,rgd_multiseed_final,vod,vod_code_backup,vod_path_migration_backup}
mkdir -p docs/results
for f in results_test.md results_test.json results_val.md temporal_physics_test.md latency_physics.json; do
  [ -f "outputs/rgd_stage2_v2/$f" ] && cp "outputs/rgd_stage2_v2/$f" docs/results/
done
echo "##### tests after the cleanup"; python -m pytest -q tests
for m in improve_rgd_stage2 build_rgd_cache_v2 add_paper_occlusion analyse_temporal_consistency run_vod_pagnn; do python -m "scripts.$m" --help >/dev/null; done
python scripts/train_pagnn_paper_stage1.py --help >/dev/null
git add -A; git diff --cached --quiet || git commit -q -m "Archive old prototypes and results, add final results and README"
echo; echo "FINISHED. Nothing was deleted and nothing was pushed. Undo: git checkout before-cleanup"

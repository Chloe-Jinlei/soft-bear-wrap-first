#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source params.sh
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 QD_NUM_THREADS=2
if [[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  export GLCONTEXT_DEVICE_INDEX=0
fi
run="${1:-runs/v2-fresh}"
if [[ -e "$run" || -e "$run.log" ]]; then echo "Choose an unused output directory" >&2; exit 1; fi
mkdir -p "$(dirname "$run")"
# The optional second argument reuses a particular recorded jaw opening.
# In either mode start the entire physical simulation at t=0.
release=(--select-release)
if [[ -n "${2:-}" ]]; then release=(--release-profile "$2"); fi
python soft_run.py "$run" --checkpoint "${release[@]}" --seam-plan seam-plan.json --paw-plan v2-paws.json 2>&1 | tee "$run.log"
mv "$run.log" "$run/solve.log"
python panda_actual.py --run "$run"
status=0
python soft_audit.py --run "$run" --jobs "${JOBS:-5}" || status=$?
test -s "$run/audit/summary.json"
python soft_film.py --run "$run" --scale 1.0 --audit-overlay --frames 0 150 325 910 1090 1750 2220 2490 2700 2820 -1
python verify_results.py "$run"
exit "$status"

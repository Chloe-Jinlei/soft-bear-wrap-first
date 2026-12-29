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
run="${1:-runs/new-soft}"
if [[ -e "$run" || -e "$run.log" ]]; then echo "Choose an unused output directory" >&2; exit 1; fi
mkdir -p "$(dirname "$run")"
variant="${2:-held}"
case "$variant" in
    held) plan=paw-plan.json ;;
    released) plan=release-plan.json ;;
    *) echo "Use held or released" >&2; exit 2 ;;
esac
python soft_run.py "$run" --checkpoint --release-profile release-profile.json --paw-plan "$plan" 2>&1 | tee "$run.log"
mv "$run.log" "$run/solve.log"
python panda_actual.py --run "$run"
status=0
python soft_audit.py --run "$run" --jobs "${JOBS:-5}" || status=$?
test -s "$run/audit/summary.json"
python soft_film.py --run "$run" --scale 1.0
python verify_results.py "$run"
exit "$status"

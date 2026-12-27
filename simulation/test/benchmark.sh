#!/bin/bash
# Overnight GPU profiling and benchmarking.
# Runs the simulation at various grid sizes, models, and
# wind speeds. Writes results to test/benchmark_results/BENCHMARK.md.
# Set BENCHMARK_REPORT to explicitly choose another report path.
#
# Usage: SDL_VIDEODRIVER=x11 bash test/benchmark.sh [binary] [solver args...]

set -e

BINARY="${1:-./build/3d_fluid_simulation_car}"
EXTRA_ARGS=("${@:2}")
RESULTS_DIR="test/benchmark_results"
REPORT="${BENCHMARK_REPORT:-$RESULTS_DIR/BENCHMARK.md}"
STARTED=$(date -u '+%Y-%m-%d %H:%M UTC')

if [ ! -x "$BINARY" ]; then
    echo "Binary not found: $BINARY" >&2
    exit 1
fi

mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*.json "$RESULTS_DIR"/*.log

MODELS=(
    "ahmed25:assets/3d-files/ahmed_25deg_m.obj"
    "ahmed35:assets/3d-files/ahmed_35deg_m.obj"
    "car:assets/3d-files/car-model.obj"
)

WIND_SPEEDS=(0.5 1.0 1.5 2.0 3.0)
DURATION=15

# Run a single benchmark and append to CSV
run_bench() {
    local label=$1
    local model_path=$2
    local wind=$3
    local csv=$4
    local manifest="$RESULTS_DIR/$label-$wind.json"
    local log="$RESULTS_DIR/$label-$wind.log"
    local rc=0

    echo "  $label wind=$wind..."

    "$BINARY" \
        --wind="$wind" \
        --duration="$DURATION" \
        --model="$model_path" \
        --collision=1 \
        --manifest="$manifest" \
        "${EXTRA_ARGS[@]}" >"$log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ] || [ ! -s "$manifest" ]; then
        echo "  run failed (exit $rc), see $log" >&2
        exit $((rc ? rc : 1))
    fi

    python3 - "$label" "$wind" "$manifest" "$csv" <<'PY'
import json, sys

label, wind, manifest, csv = sys.argv[1:]
with open(manifest) as f:
    m = json.load(f)

lat = m.get("lattice") or {}
params = m.get("parameters") or {}
model = m.get("model") or {}
results = m.get("results") or {}
grid = lat.get("grid") or params.get("grid") or []

def fmt(value, spec, default):
    return format(value, spec) if isinstance(value, (int, float)) else default

row = [
    label,
    wind,
    "x".join(str(n) for n in grid) or "?",
    fmt(lat.get("reynolds_effective"), ".0f", "?"),
    fmt(results.get("cd"), ".3f", "nan"),
    results.get("cd_samples") if results.get("cd_samples") is not None else 0,
    model.get("solid_cells") if model.get("solid_cells") is not None else "?",
    fmt(m.get("wall_seconds"), ".1f", "?"),
    params.get("duration", "?"),
]
with open(csv, "a") as f:
    f.write(",".join(str(v) for v in row) + "\n")
PY
}

# Main benchmark loop
CSV="$RESULTS_DIR/results.csv"
echo "model,wind_speed,grid,re,cd,cd_samples,solid_cells,time_s,duration_s" > "$CSV"

echo "=== Starting benchmark ==="
echo ""

for entry in "${MODELS[@]}"; do
    IFS=':' read -r label model_path <<< "$entry"
    echo "Model: $label"
    for wind in "${WIND_SPEEDS[@]}"; do
        run_bench "$label" "$model_path" "$wind" "$CSV"
    done
    echo ""
done

echo "=== Benchmark complete ==="
echo ""

mkdir -p -- "$(dirname -- "$REPORT")"
cat > "$REPORT" << 'HDR'
# Benchmark Results

GPU profiling and Cd measurements across grid sizes,
models, and wind speeds. Generated automatically.

HDR

{
echo "## System Info"
echo ""
GPU=$(python3 - "$RESULTS_DIR" <<'PY'
import glob, json, sys

for path in sorted(glob.glob(sys.argv[1] + "/*.json")):
    try:
        with open(path) as f:
            renderer = (json.load(f).get("gl") or {}).get("renderer")
    except (OSError, ValueError, AttributeError):
        continue
    if renderer:
        print(renderer)
        break
else:
    print("unknown")
PY
)
echo "- GPU: $GPU"
echo "- Date: $STARTED"
echo ""

# Generate markdown table from the manifests collected in the CSV
echo "## Results"
echo ""
RUN_DURATION=$(awk -F, 'NR>1 && $9 != "?" {print $9; exit}' "$CSV")
echo "Duration: ${RUN_DURATION:-?}s per run"
echo ""
echo "| Model | Wind | Grid | Re | Cd | Cd Samples | Solid Cells | Time (s) |"
echo "|-------|------|------|----|----|------------|-------------|----------|"

tail -n +2 "$CSV" | while IFS=',' read -r model wind grid re cd samples solids time_s _duration; do
    echo "| $model | $wind | $grid | $re | $cd | $samples | $solids | $time_s |"
done

echo ""

# Cd comparison section
echo "## Ahmed Body Comparison"
echo ""
echo "Published experimental Cd (Re > 10^5):"
echo "- Ahmed 25 deg: 0.25 - 0.30"
echo "- Ahmed 35 deg: 0.35 - 0.40"
echo ""
echo "Our simulation runs at Re ~ 160 (limited by grid"
echo "resolution and stability). At this Re, viscous drag"
echo "dominates and Cd is much higher than the high-Re"
echo "experimental values. This is expected physics, not a"
echo "bug. Reaching experimental Cd requires either larger"
echo "grids (256+ cells in each dimension) or a subgrid"
echo "turbulence model like Smagorinsky."
echo ""

# Performance section
echo "## Performance Notes"
echo ""
echo "The simulation uses OpenGL 4.3 compute shaders for"
echo "all LBM operations. Each frame runs 5 LBM substeps"
echo "(collision + streaming)."
} >> "$REPORT"

echo ""
echo "Report written to $REPORT"
echo "Raw data at $CSV"

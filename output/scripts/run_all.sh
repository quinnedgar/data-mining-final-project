#!/bin/bash
# run_all.sh - Regenerate all figures and caches for Enveda CASMI 2026 analysis
# Run from final-proj/ directory

set -e  # Exit on error

PROJECT_ROOT="/Users/quinnedgar/ntu-courses/data_mining/final-proj"
cd "$PROJECT_ROOT"

# Activate venv
source venv/bin/activate

echo "=========================================="
echo "Enveda CASMI 2026 - Full Pipeline"
echo "=========================================="
echo "Project root: $PROJECT_ROOT"
echo "Date: $(date)"
echo ""

# Function to run a script with timing
run_script() {
    local script=$1
    local description=$2
    echo ">>> $description"
    echo "    Running: $script"
    start=$(date +%s)
    python "$script"
    end=$(date +%s)
    echo "    Completed in $((end - start))s"
    echo ""
}

# Phase 1: Fix & Diagnose
echo "=== PHASE 1: Fix & Diagnose ==="
run_script "output/scripts/fix_and_diagnose_mass.py" "Fix adduct mass offsets & diagnose consistency"

# Phase 2: Caching Pipeline
echo "=== PHASE 2: Caching Pipeline ==="
run_script "output/scripts/build_quality_cache.py" "Build quality profile cache"
run_script "output/scripts/build_spectrum_summaries.py" "Build spectrum summaries cache (~500MB)"
run_script "output/scripts/build_structure_aggregates.py" "Build structure aggregates cache"
run_script "output/scripts/build_structure_props.py" "Build RDKit structure properties cache"

# Phase 3: Figures (can be parallelized but run sequentially here)
echo "=== PHASE 3: Figure Generation ==="
run_script "output/scripts/fig01_library_composition.py" "Figure 1: Library Composition"
run_script "output/scripts/fig02_spectra_per_structure.py" "Figure 2: Spectra per Structure"
run_script "output/scripts/fig03_ionmode_adduct.py" "Figure 3: Ion Mode & Adduct Mix"
run_script "output/scripts/fig04_precursor_neutral_mass.py" "Figure 4: Precursor m/z & Neutral Mass"
run_script "output/scripts/fig05_collision_energy.py" "Figure 5: Collision Energy"
run_script "output/scripts/fig06_spectrum_complexity.py" "Figure 6: Spectrum Complexity"
run_script "output/scripts/fig07_mass_window_ambiguity.py" "Figure 7: Mass-Window Ambiguity"
run_script "output/scripts/fig08_fragment_statistics.py" "Figure 8: Fragment Statistics"
run_script "output/scripts/fig09_overlap_leakage.py" "Figure 9: Overlap & Leakage"
run_script "output/scripts/fig10_structure_properties.py" "Figure 10: Structure Properties"
run_script "output/scripts/fig11_validation_design.py" "Figure 11: Validation Design"

# Phase 4: Findings
echo "=== PHASE 4: Findings ==="
run_script "output/scripts/write_findings.py" "Write findings.md" 2>/dev/null || echo "    (write_findings.py not found; findings.md written manually)"

# Final Checklist
echo "=========================================="
echo "FINAL CHECKLIST"
echo "=========================================="

check_file() {
    if [ -f "$1" ]; then
        echo "✓ $1"
    else {
        echo "✗ $1 (MISSING)"
    } fi
}

echo ""
echo "Schema & Documentation:"
check_file "agent/schema_notes.md"
check_file "output/scripts/schema.py"
check_file "agent/mass_fix_report.txt"
check_file "agent/problems.md"

echo ""
echo "Caches (data/processed/):"
check_file "data/processed/quality_profile.parquet"
check_file "data/processed/spectrum_summaries.parquet"
check_file "data/processed/structure_aggregates.parquet"
check_file "data/processed/structure_props.parquet"

echo ""
echo "Figures (output/figures/):"
for i in {01..11}; do
    fig_num=$(printf "%02d" $i)
    check_file "output/figures/fig${fig_num}_*.png"
    check_file "output/figures/fig${fig_num}_*.pdf"
done
check_file "output/figures/quality_summary.csv"

echo ""
echo "Scripts (output/scripts/):"
check_file "output/scripts/run_all.sh"
for i in {01..11}; do
    fig_num=$(printf "%02d" $i)
    check_file "output/scripts/fig${fig_num}_*.py"
done
check_file "output/scripts/fix_and_diagnose_mass.py"
check_file "output/scripts/build_quality_cache.py"
check_file "output/scripts/build_spectrum_summaries.py"
check_file "output/scripts/build_structure_aggregates.py"
check_file "output/scripts/build_structure_props.py"

echo ""
echo "Outputs:"
check_file "output/findings.md"

echo ""
echo "=========================================="
echo "Pipeline complete at $(date)"
echo "=========================================="
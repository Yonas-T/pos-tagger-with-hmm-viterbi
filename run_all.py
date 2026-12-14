"""Reproduce every reported number from the raw corpus with one command:

    python run_all.py

Phases are added here as they are implemented.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["src/preprocess.py"],          # Phase 1 / Task 1
    ["src/tune.py"],                # Phase 2 / Task 2 D-E (validation only)
    ["src/train.py"],               # Phase 2 / Task 2 A-C, saves models/
    ["tests/test_viterbi.py"],      # Phase 3: decoder correctness
    ["src/worked_example.py"],      # Phase 3: hand trace == code
    ["src/phase3_demo.py"],         # Phase 3: tagged sentences, underflow, complexity
    ["src/phase4_demo.py"],         # Phase 4: tagger tool on sentences not in WIC
    ["tests/test_metrics.py"],      # Phase 5: metrics == scikit-learn (skipped if not installed)
    ["src/evaluate.py"],            # Phase 5: test-set evaluation + baseline
    ["src/gpac.py"],                # Phase 6: GPAC application (skips if data/raw/GPAC.txt is missing)
    ["src/gpac_manual_eval.py"],    # Phase 6: GPAC manual evaluation (skips until sheets are filled)
    ["src/error_analysis.py"],      # Phase 7: error evidence (analysis text is hand-written)
]

for step in STEPS:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / step[0]), *step[1:]], check=True, cwd=ROOT)

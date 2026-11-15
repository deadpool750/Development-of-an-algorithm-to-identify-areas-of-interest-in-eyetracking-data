"""Run agglomerative sensitivity analysis with Statistica exports.

Run from the repository root:
    python experiments/sensitivity_analysis/agglomerative_sensitivity_analysis.py --participants 1 2

The shared implementation is in dbscan_sensitivity_analysis.py.
Both files must be placed in the same directory.
"""

from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from dbscan_sensitivity_analysis import run_analysis


if __name__ == "__main__":
    run_analysis("agglomerative")
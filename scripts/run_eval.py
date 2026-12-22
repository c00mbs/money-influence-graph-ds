"""Run the labelled evaluation and print stable JSON (CI-friendly)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.evaluate import evaluate_all

if __name__ == "__main__":
    print(json.dumps(evaluate_all(), indent=2, sort_keys=True))

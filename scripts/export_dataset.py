"""Export the fictional filing corpus to data/fictional_filings.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.data import write_dataset_json

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "fictional_filings.json"
    print(f"wrote {write_dataset_json(out)}")

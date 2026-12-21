"""Import locations for the research modules and immutable evaluator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src/preprocessing", "src/feature_extraction", "src/retrieval", "src/evaluation", "src/evaluation/deepfashion", "week7/src", "week7/scripts"):
    sys.path.append(str(ROOT / folder))

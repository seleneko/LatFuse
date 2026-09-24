import sys
from pathlib import Path

_STITCHFUSION = Path(__file__).resolve().parents[1] / "stitchfusion"
if str(_STITCHFUSION) not in sys.path:
    sys.path.insert(0, str(_STITCHFUSION))

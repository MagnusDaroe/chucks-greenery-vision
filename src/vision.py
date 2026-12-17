"""Entry point: python3 src/vision.py round|collect|import|status  (see greenery_vision/loop.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greenery_vision.loop import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

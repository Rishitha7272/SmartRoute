import pathlib
import sys

# make main.py, router.py, ... importable from the tests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

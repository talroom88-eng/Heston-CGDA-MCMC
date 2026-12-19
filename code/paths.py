"""Portable path resolver for the Heston Known-Core CG-DA-MCMC v25 package."""
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = DATA_DIR / "results_json"
FIG_DIR = ROOT_DIR / "figures"
PAPER_DIR = ROOT_DIR / "manuscript"
CACHE_DIR = ROOT_DIR / "cache"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

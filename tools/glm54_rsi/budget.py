"""Compatibility exports for legacy scripts."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"3rdparty/HybridRSI")]
from adapters.resources.ascend import Pool
from hybridrsi.scheduler.ledger import charge
from hybridrsi.store import atomic, get, event, exclusive, Blocked, Exhausted

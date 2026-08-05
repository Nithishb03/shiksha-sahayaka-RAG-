"""Top-level runner.

This wrapper allows running the app from the repository root by delegating
to the inner project `run.py` located at `Shiksha Sahayak/run.py`.

It uses runpy to execute the inner file as __main__ so the behavior matches
running the inner script directly.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(HERE, 'Shiksha Sahayak')
INNER = os.path.join(PROJECT_DIR, 'run.py')

if not os.path.exists(INNER):
    print(f"Inner run.py not found at: {INNER}")
    sys.exit(2)

# Ensure the inner project folder is on sys.path so imports inside it work
sys.path.insert(0, PROJECT_DIR)

# Execute the inner run.py as a script
runpy.run_path(INNER, run_name='__main__')

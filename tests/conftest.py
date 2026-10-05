import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# The app resolves assets/ and storage/ relative to the repository root.
os.chdir(ROOT)

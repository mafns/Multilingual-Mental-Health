import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# The app resolves assets/ and storage/ relative to the repository root.
os.chdir(ROOT)

# A fixed test key, so tests never create storage/data.key in the repository.
os.environ.setdefault("DATA_ENCRYPTION_KEY", "kWm3oGQbTt1z6qx3nC9oZ8F1m3Gm0r6r1y2Q3a4b5c8=")

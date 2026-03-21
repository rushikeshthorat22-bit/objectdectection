import os
import sys

# Ensure repository root is importable when running as a Vercel function.
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from web_app import app

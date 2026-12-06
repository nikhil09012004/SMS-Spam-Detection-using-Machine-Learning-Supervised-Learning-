"""Vercel entry point for the existing Flask prediction service."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ml-service"))

from app import app, load_models

if not load_models():
    raise RuntimeError("SpamShield model loading failed. Check deployment logs.")

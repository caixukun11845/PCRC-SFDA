"""Paths shared by the AMOS source-training, adaptation and evaluation chain."""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("SFDA_DATA_ROOT", "/home/chenxu/dataset/amos"))
TRAIN_DIR = DATA_ROOT / "train"
VALID_DIR = DATA_ROOT / "valid"
TEST_DIR = DATA_ROOT / "test"
PARAM_DIR = PROJECT_DIR / "param"
OUTPUT_DIR = Path(os.environ.get("SFDA_OUTPUT_DIR", str(PROJECT_DIR / "outputs")))
ADAPT_DIR = OUTPUT_DIR / "adapted"
LOG_DIR = ADAPT_DIR / "logs"
SOURCE_CHECKPOINT = Path(
    os.environ.get("SFDA_SOURCE_CHECKPOINT", str(PARAM_DIR / "source_best.pth"))
)
TEST_CHECKPOINT = Path(
    os.environ.get("SFDA_TEST_CHECKPOINT", str(ADAPT_DIR / "best_model.pth"))
)

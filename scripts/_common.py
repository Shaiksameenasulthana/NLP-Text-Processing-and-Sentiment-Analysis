from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
def base_parser(description, *, text_column_required=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, help="Path to the local CSV dataset.")
    parser.add_argument("--text-column", required=text_column_required, default=None, help="Column containing review text.")
    parser.add_argument("--output", default="data/processed", help="Output directory.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit.")
    return parser

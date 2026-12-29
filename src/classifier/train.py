import argparse
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

def parse_args():
    parser = argparse.ArgumentParser(description="BBC News TF-IDF + Linear SVM trainer")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/bbc"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    return parser.parse_args()

def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Ready to train using {args.data_dir}; save artifacts to {args.out_dir}")

if __name__ == "__main__":
    main()

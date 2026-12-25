"""Launch each original stage in a separate Python process."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["router", "specialist"])
    p.add_argument("action", nargs="?", default="train", choices=["train", "check", "pilot", "report"])
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "-B", "-u", "-m", f"scripts.train_{args.stage}", args.action], cwd=root, check=True)


if __name__=="__main__":
    main()

"""Run from the project root with python -m scripts.collect_hose."""
import argparse

from src.data.hose import audit, collect

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect HOSE disclosure metadata only")
    parser.add_argument("--as-of", required=True, help="ISO timestamp with offset")
    cutoff = parser.parse_args().as_of
    print(audit(collect(as_of=cutoff).name, as_of=cutoff))


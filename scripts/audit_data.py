import argparse
from src.data_audit import audit_dataset
from src.utils import load_config, resolve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=load_config()["data_root"])
    parser.add_argument("--output", default="results/data_audit")
    parser.add_argument("--phash-radius", type=int, default=4)
    args = parser.parse_args()
    print(audit_dataset(resolve(args.data_root), resolve(args.output), args.phash_radius))

if __name__ == "__main__":
    main()

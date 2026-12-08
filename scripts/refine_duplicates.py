import argparse
from src.duplicate_review import refine_duplicate_groups
from src.utils import load_config, resolve

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default=load_config()["data_root"])
    p.add_argument("--audit-dir",default="results/data_audit")
    args=p.parse_args()
    refine_duplicate_groups(resolve(args.data_root),resolve(args.audit_dir))

if __name__=="__main__": main()

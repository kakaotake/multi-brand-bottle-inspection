import argparse
from src.review_tools import build_review_pack
from src.utils import load_config,resolve


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default=load_config()["data_root"])
    p.add_argument("--audit-dir",default="results/data_audit")
    p.add_argument("--split-dir",default="results/resplit")
    p.add_argument("--output",default="results/review")
    p.add_argument("--decisions",help="Human-exported annotation_decisions.json")
    p.add_argument("--pair-limit",type=int,default=200)
    args=p.parse_args()
    if args.pair_limit<0:p.error("pair-limit must be nonnegative")
    print(build_review_pack(resolve(args.data_root),resolve(args.audit_dir),resolve(args.split_dir),resolve(args.output),
                            resolve(args.decisions) if args.decisions else None,args.pair_limit))


if __name__=="__main__":main()

#!/usr/bin/env python3
"""Re-runs training with the arguments stored in a finished run, with selected arguments replaced."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(REPO, "train_with_synthetic_bags.py")
COMBINED = "data/combined"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-results",
                    default=os.path.join(REPO, "foundation_models/hoptimus0_multiseed/seed_446/results.json"))
    ap.add_argument("--master", default=os.path.join(COMBINED, "combined_master.csv"))
    ap.add_argument("--h5-dir", default=os.path.join(COMBINED, "features_merged"))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, required=True, help="physical GPU id (gpu_device)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one trainer arg (true/false for flags)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.output_dir = os.path.abspath(args.output_dir)

    accepted = set(re.findall(r"add_argument\(\s*['\"]--(\w+)", open(TRAIN).read()))
    with open(args.ref_results) as f:
        ref = json.load(f)["args"]
    ref.update(h5_directory=args.h5_dir, master_df_path=args.master,
               output_dir=args.output_dir, random_state=args.seed, gpu_device=args.gpu)
    for k in ("load_checkpoint", "start_epoch"):
        ref.pop(k, None)
    for kv in args.set:
        k, _, v = kv.partition("=")
        ref[k] = {"true": True, "false": False}.get(v.lower(), v)

    cmd, skipped = [sys.executable, TRAIN], []
    for k, v in ref.items():
        if k not in accepted:
            skipped.append(k)
        elif v is True:
            cmd.append(f"--{k}")
        elif v is not None and v is not False:
            cmd += [f"--{k}", str(v)]
    print(f"reference: {args.ref_results}")
    if skipped:
        print(f"skipped reference args the trainer does not accept: {skipped}")
    print("command:\n  " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return 0
    os.makedirs(args.output_dir, exist_ok=True)
    os.chdir(REPO)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    sys.exit(main())

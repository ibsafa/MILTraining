#!/usr/bin/env python3
"""Writes full-slide predictions for each checkpoint and split, and for an external directory of feature files."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_OUT = "outputs/dumps"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run directories or globs; each needs results.json and best_model.pt")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test", "holdout", "none"],
                    help="which of the run's own splits to score (holdout only for runs that had one; "
                         "'none' = external directories only)")
    ap.add_argument("--tag", default=None, help="free label, ignored; lets a launcher find this process")
    ap.add_argument("--external-h5-dir", action="append", default=[],
                    help="score every .h5 in these directories with each checkpoint (first dir wins per stem)")
    ap.add_argument("--external-meta", default=None,
                    help="optional table with slide_name (or image_id) plus case_id / diagnosis, joined by stem")
    ap.add_argument("--external-name", default="external", help="split name used for the external rows")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index; -1 for CPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--max-slides", type=int, default=None, help="score at most this many slides per split (tests)")
    ap.add_argument("--dry-run", action="store_true", help="report split sizes and stop before scoring")
    args = ap.parse_args(argv)
    args.runs = [os.path.abspath(p) for p in args.runs]
    args.external_h5_dir = [os.path.abspath(p) for p in args.external_h5_dir]
    if args.external_meta:
        args.external_meta = os.path.abspath(args.external_meta)
    args.out = os.path.abspath(args.out)
    if "none" in args.splits:
        args.splits = []
    return args


def expand_runs(patterns):
    runs = []
    for p in patterns:
        hits = sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p]
        for h in hits:
            if os.path.isfile(os.path.join(h, "results.json")) and os.path.isfile(os.path.join(h, "best_model.pt")):
                runs.append(h)
            else:
                print(f"skip {h}: no results.json + best_model.pt")
    return runs


def attention_stats(attn):
    """attn: 1-D numpy array of attention weights (sums to 1)."""
    import numpy as np
    a = np.asarray(attn, dtype=np.float64)
    n = int(a.size)
    a = a / max(a.sum(), 1e-12)
    h = float(-(a * np.log(np.clip(a, 1e-300, None))).sum())
    hn = h / math.log(n) if n > 1 else float("nan")
    return h, hn, n, float(a.max())


def score_loader(model, ds, device, workers, class_names, max_slides=None, progress_every=200):
    """Iterate a dataset in full-slide mode, batch size 1; return list of per-slide dicts (no ids)."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from modules import collate_fn

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate_fn)
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i, (feats, label) in enumerate(loader):
            if max_slides is not None and i >= max_slides:
                break
            label = int(label[0]) if hasattr(label, "__len__") else int(label)
            logits, attn = model(feats.to(device), return_attention=True)
            p = torch.softmax(logits, dim=1).squeeze(0).float().cpu().numpy()
            h, hn, n, amax = attention_stats(attn.squeeze(0).float().cpu().numpy())
            assert abs(float(p.sum()) - 1.0) < 1e-3, f"probabilities do not sum to 1 (slide {i})"
            assert n == feats.shape[1] and h <= math.log(max(n, 2)) + 1e-6, f"entropy/patch-count check failed (slide {i})"
            order = np.argsort(-p)
            rows.append(dict(idx=i, label=label, pred=int(order[0]), top2=int(order[1]) if len(order) > 1 else int(order[0]),
                             conf=float(p[order[0]]), probs=p, entropy=h, entropy_norm=hn, n_patches=n, max_attn=amax))
            if (i + 1) % progress_every == 0:
                print(f"    {i + 1}/{len(ds)} slides, {time.time() - t0:.0f} s", flush=True)
    return rows


def rows_to_frame(rows, class_names, run_name, seed, split, names, meta):
    """names[i] -> slide_name for row i; meta: DataFrame indexed by slide_name with MRN/case_id/diagnosis."""
    import pandas as pd
    out = []
    for r in rows:
        name = names[r["idx"]]
        m = meta.loc[name] if (meta is not None and name in meta.index) else None
        true = class_names[r["label"]] if 0 <= r["label"] < len(class_names) else (
            str(m["diagnosis"]) if m is not None and "diagnosis" in m and pd.notna(m["diagnosis"]) else "")
        d = dict(run=run_name, seed=seed, split=split, slide_name=name,
                 MRN=str(m["MRN"]) if m is not None and "MRN" in m else "",
                 case_id=str(m["case_id"]) if m is not None and "case_id" in m else "",
                 true=true, pred=class_names[r["pred"]], top2=class_names[r["top2"]], conf=round(r["conf"], 6))
        d.update({f"p_{c}": round(float(r["probs"][k]), 6) for k, c in enumerate(class_names)})
        d.update(entropy=round(r["entropy"], 6), entropy_norm=round(r["entropy_norm"], 6) if not math.isnan(r["entropy_norm"]) else float("nan"),
                 n_patches=r["n_patches"], max_attn=round(r["max_attn"], 6))
        out.append(d)
    return pd.DataFrame(out)


def summarize(df, class_names):
    from sklearn.metrics import f1_score
    lab = df[df["true"].isin(class_names)]
    s = dict(n=int(len(df)), n_labelled=int(len(lab)))
    if len(lab):
        s["accuracy"] = round(float((lab["true"] == lab["pred"]).mean()), 4)
        s["macro_f1"] = round(float(f1_score(lab["true"], lab["pred"], average="macro", labels=class_names, zero_division=0)), 4)
        s["per_class_recall"] = {c: (round(float((g["pred"] == c).mean()), 4), int(len(g))) for c, g in lab.groupby("true")}
    s["entropy_norm_median"] = round(float(df["entropy_norm"].median()), 4) if len(df) else None
    s["n_patches_median"] = int(df["n_patches"].median()) if len(df) else None
    return s


def replay_split(run_dir, holdout_needed):
    """Rebuild the run's dataloaders exactly as the trainer did. Returns (loaders dict, class_names, master)."""
    import pandas as pd
    import score_test_by_scanner as S
    T = S.T
    args = json.load(open(os.path.join(run_dir, "results.json")))["args"]
    master = pd.read_csv(args["master_df_path"])
    holdout = None
    if args.get("pathologist_review_file"):
        holdout, _ = T.load_pathologist_review(args["pathologist_review_file"], master)
    elif args.get("holdout_slides_file") and hasattr(T, "load_holdout_slides_file"):
        holdout = T.load_holdout_slides_file(args["holdout_slides_file"], master)
    if holdout_needed and not holdout:
        print(f"  {run_dir}: no holdout set in this run; 'holdout' split skipped")
    S.set_seed(args["random_state"])
    train_loader, val_loader, test_loader, holdout_loader = S.create_patient_level_dataloaders(
        h5_directory=args["h5_directory"], master_df=master, train_batch_size=args["batch_size"], num_workers=0,
        val_split=args["val_split"], test_split=args["test_split"], random_state=args["random_state"],
        stratify_by_slide_distribution=True, max_iterations=100, min_patches=args["min_patches"],
        max_patches=args["max_patches"], random_sampling=True,
        use_bag_size_stratification=not args.get("disable_bag_stratification", False),
        num_bins=args.get("stratification_bins", 4), holdout_slide_names=holdout)
    l2n = train_loader.dataset.label_to_diagnosis
    class_names = [l2n[i] for i in sorted(l2n)]
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader, "holdout": holdout_loader}
    return args, loaders, class_names, master


def main(argv=None) -> int:
    a = parse_args(argv)
    sys.path.insert(0, os.path.join(REPO, "cohort_v2"))
    import score_test_by_scanner as S
    import pandas as pd
    import torch

    runs = expand_runs(a.runs)
    if not runs:
        print("no runs found", file=sys.stderr)
        return 2
    print(f"runs: {len(runs)} | splits: {a.splits} | external dirs: {len(a.external_h5_dir)} | out: {a.out}")
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() and a.gpu >= 0 else "cpu")

    ext_paths, ext_names = [], []
    if a.external_h5_dir:
        seen = {}
        for d in a.external_h5_dir:
            for p in sorted(glob.glob(os.path.join(d, "*.h5"))):
                stem = os.path.splitext(os.path.basename(p))[0]
                seen.setdefault(stem, p)
        ext_paths = list(seen.values())
        ext_names = [os.path.splitext(os.path.basename(p))[0] + ".svs" for p in ext_paths]
        print(f"external slides: {len(ext_paths)}")
    ext_meta = None
    if a.external_meta:
        em = pd.read_csv(a.external_meta, dtype=str)
        col = next((c for c in ("slide_name", "image_id", "slide", "stem") if c in em.columns), None)
        if col is None:
            raise SystemExit(f"--external-meta has no slide column; columns {list(em.columns)}")
        em["_name"] = em[col].map(lambda s: os.path.splitext(os.path.basename(str(s).strip()))[0] + ".svs")
        ext_meta = em.drop_duplicates("_name").set_index("_name")
        print(f"external meta rows: {len(ext_meta)} (joined on {col!r})")

    os.makedirs(a.out, exist_ok=True)
    index = []
    columns_printed = False
    for run_dir in runs:
        run_name = os.path.relpath(run_dir, os.path.join(REPO, "foundation_models")).replace(os.sep, "__") \
            if run_dir.startswith(os.path.join(REPO, "foundation_models")) else os.path.basename(run_dir.rstrip("/"))
        print(f"\n== {run_name}")
        rargs, loaders, class_names, master = replay_split(run_dir, "holdout" in a.splits)
        seed = int(rargs["random_state"])
        meta = master.drop_duplicates("slide_name").set_index("slide_name")
        sizes = {k: (len(v.dataset) if v is not None else 0) for k, v in loaders.items()}
        print(f"  split sizes: {sizes} | classes: {class_names}")
        if a.dry_run:
            index.append(dict(run=run_name, seed=seed, sizes=sizes))
            continue
        model, ck_names = S.load_model(os.path.join(run_dir, "best_model.pt"), device, rargs)
        if ck_names and ck_names != class_names:
            print(f"  NOTE: checkpoint class order {ck_names} != dataset order {class_names}; using the dataset order")
        out_dir = os.path.join(a.out, run_name)
        os.makedirs(out_dir, exist_ok=True)
        summary = dict(run=run_name, seed=seed, run_dir=run_dir, class_names=class_names, splits={})

        for split in a.splits:
            loader = loaders.get(split)
            if loader is None:
                continue
            ds = loader.dataset
            ds.set_full_slide_mode(True)
            names = [os.path.basename(f).replace(".h5", ".svs") for f in ds.h5_files]
            print(f"  scoring {split}: {len(ds)} slides, full-slide")
            rows = score_loader(model, ds, device, a.workers, class_names, a.max_slides)
            df = rows_to_frame(rows, class_names, run_name, seed, split, names, meta)
            path = os.path.join(out_dir, f"{split}_predictions.csv")
            df.to_csv(path, index=False)
            if not columns_printed:
                print(f"  columns: {list(df.columns)}")
                columns_printed = True
            summary["splits"][split] = summarize(df, class_names)
            print(f"  {split}: {summary['splits'][split]}")
            index.append(dict(run=run_name, seed=seed, split=split, path=path, n=int(len(df))))

        if ext_paths:
            ds = S.H5Slides(ext_paths, [-1] * len(ext_paths))
            print(f"  scoring {a.external_name}: {len(ds)} slides, full-slide")
            rows = score_loader(model, ds, device, a.workers, class_names, a.max_slides)
            df = rows_to_frame(rows, class_names, run_name, seed, a.external_name, ext_names, ext_meta)
            path = os.path.join(out_dir, f"{a.external_name}_predictions.csv")
            df.to_csv(path, index=False)
            summary["splits"][a.external_name] = summarize(df, class_names)
            print(f"  {a.external_name}: {summary['splits'][a.external_name]}")
            index.append(dict(run=run_name, seed=seed, split=a.external_name, path=path, n=int(len(df))))

        sfx = f"_{a.tag}" if a.tag else ""
        json.dump(summary, open(os.path.join(out_dir, f"summary{sfx}.json"), "w"), indent=2)

    sfx = f"_{a.tag}" if a.tag else ""
    json.dump(index, open(os.path.join(a.out, f"index{sfx}.json"), "w"), indent=2)
    print(f"\nindex: {os.path.join(a.out, f'index{sfx}.json')} ({len(index)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Loads a trained model, replays its patient-level split and scores the test slides."""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
from torch.utils.data import DataLoader
from modules import GatedMILClassifier, create_patient_level_dataloaders, set_seed, collate_fn
import train_with_synthetic_bags as T


def seeds_arg(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def load_model(path, device, args):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck.get("model_config", {})
    m = GatedMILClassifier(d_model=c.get("d_model", 1536), num_classes=ck.get("num_classes", len(ck.get("class_names") or [])) or 10,
                           latent_dim=c.get("latent_dim", args.get("latent_dim", 128)),
                           dropout=c.get("dropout", args.get("dropout", 0.0)),
                           attention_dropout=c.get("attention_dropout", args.get("attention_dropout", 0.0)),
                           use_batch_norm=c.get("use_batch_norm", args.get("use_batch_norm", False)))
    m.load_state_dict(ck["model_state_dict"])
    return m.to(device).eval(), list(ck.get("class_names") or [])


def score_seed(run_dir, gpu, sampled, workers):
    args = json.load(open(os.path.join(run_dir, "results.json")))["args"]
    master = pd.read_csv(args["master_df_path"])
    holdout = None
    if args.get("pathologist_review_file"):
        holdout, _ = T.load_pathologist_review(args["pathologist_review_file"], master)
    set_seed(args["random_state"])
    train_loader, val_loader, test_loader, _ = create_patient_level_dataloaders(
        h5_directory=args["h5_directory"], master_df=master, train_batch_size=args["batch_size"], num_workers=0,
        val_split=args["val_split"], test_split=args["test_split"], random_state=args["random_state"],
        stratify_by_slide_distribution=True, max_iterations=100, min_patches=args["min_patches"],
        max_patches=args["max_patches"], random_sampling=True,
        use_bag_size_stratification=not args.get("disable_bag_stratification", False),
        num_bins=args.get("stratification_bins", 4), holdout_slide_names=holdout)
    if test_loader is None:
        raise SystemExit(f"{run_dir}: the run had no test split (test_split={args['test_split']})")
    l2n = train_loader.dataset.label_to_diagnosis
    class_names = [l2n[i] for i in sorted(l2n)]
    ds = test_loader.dataset
    if not sampled:
        ds.set_full_slide_mode(True)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu")
    model, ck_names = load_model(os.path.join(run_dir, "best_model.pt"), device, args)
    if ck_names and ck_names != class_names:
        print(f"  NOTE: checkpoint class order {ck_names} != dataset order {class_names}; using the dataset order")
    meta = master.drop_duplicates("slide_name").set_index("slide_name")
    rows = []
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate_fn)
    with torch.no_grad():
        for i, (feats, label) in enumerate(loader):
            label = int(label[0]) if hasattr(label, "__len__") else int(label)
            name = os.path.basename(ds.h5_files[i]).replace(".h5", ".svs")
            logits = model(feats.to(device))
            p = torch.softmax(logits, dim=1).squeeze(0).float().cpu().numpy()
            if (i + 1) % 200 == 0:
                print(f"    {i + 1}/{len(ds)} slides", flush=True)
            m = meta.loc[name] if name in meta.index else {}
            scanner = str(m.get("model", "") if isinstance(m, pd.Series) else "")
            cohort = str(m.get("cohort", "") if isinstance(m, pd.Series) else "")
            if scanner in ("", "nan"):
                scanner = "old-cohort" if ("old" in cohort or cohort in ("", "nan")) else f"no-metadata({cohort})"
            rows.append(dict(seed=args["random_state"], slide_name=name, case_id=str(m.get("case_id", "")) if isinstance(m, pd.Series) else "",
                             cohort=cohort, scanner=scanner, true=class_names[int(label)], pred=class_names[int(p.argmax())],
                             **{f"p_{c}": float(p[k]) for k, c in enumerate(class_names)}))
    d = pd.DataFrame(rows)
    print(f"  seed {args['random_state']}: {len(d)} test slides, accuracy {(d.true == d.pred).mean():.3f} | scanner counts {d.scanner.value_counts().to_dict()}")
    return d, class_names


HATS10 = ['AITL', 'ALCL', 'BL', 'CHL', 'CLL', 'DLBCL', 'FL', 'MCL', 'MZL', 'PCN']


class H5Slides(torch.utils.data.Dataset):
    """features of listed slides, read like attention_export.py (f['features']); label index per class_names"""
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import h5py
        with h5py.File(self.paths[i], "r") as f:
            x = np.asarray(f["features"][:], np.float32)
        return torch.from_numpy(x), int(self.labels[i])


def score_external(run_dir, gpu, workers, master_path, h5_dir, cohort, scanner):
    """Score EVERY slide of `master` with cohort==cohort and model==scanner using this run's model (an external test:
    the model never saw these slides). Patients also present in the model's own training cohort are flagged."""
    master = pd.read_csv(master_path)
    sel = master[(master["cohort"].astype(str) == cohort) & (master["model"].astype(str) == scanner)].drop_duplicates("slide_name")
    sel = sel[sel["diagnosis"].isin(HATS10)]
    paths = [os.path.join(h5_dir, s.replace(".svs", ".h5")) for s in sel["slide_name"]]
    ok = [os.path.exists(p) for p in paths]
    sel, paths = sel[ok], [p for p, k in zip(paths, ok) if k]
    args = json.load(open(os.path.join(run_dir, "results.json"))).get("args", {})
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu")
    model, ck_names = load_model(os.path.join(run_dir, "best_model.pt"), device, args)
    class_names = ck_names or HATS10
    labels = [class_names.index(dg) for dg in sel["diagnosis"]]
    loader = DataLoader(H5Slides(paths, labels), batch_size=1, shuffle=False, num_workers=workers, collate_fn=collate_fn)
    seed = int(args.get("random_state", os.path.basename(run_dir).split("_")[-1]))
    rows = []
    with torch.no_grad():
        for i, (feats, label) in enumerate(loader):
            label = int(label[0]) if hasattr(label, "__len__") else int(label)
            p = torch.softmax(model(feats.to(device)), dim=1).squeeze(0).float().cpu().numpy()
            r = sel.iloc[i]
            rows.append(dict(seed=seed, slide_name=r["slide_name"], case_id=str(r.get("case_id", "")), cohort=cohort, scanner=scanner,
                             in_old_patient=bool(r.get("in_old_patient", False)), in_old_case=bool(r.get("in_old_case", False)),
                             true=class_names[label], pred=class_names[int(p.argmax())],
                             **{f"p_{c}": float(p[k]) for k, c in enumerate(class_names)}))
            if (i + 1) % 200 == 0:
                print(f"    {i + 1}/{len(sel)} slides", flush=True)
    d = pd.DataFrame(rows)
    fresh = d[~d["in_old_patient"]]
    print(f"  seed {seed} (external): {len(d)} {cohort}/{scanner} slides, accuracy {(d.true == d.pred).mean():.3f} | "
          f"patients unseen by this model: {len(fresh)} slides, accuracy {(fresh.true == fresh.pred).mean():.3f}")
    return d, class_names


def summarize(d, class_names):
    from sklearn.metrics import f1_score, balanced_accuracy_score
    lines, out = [], {}

    def block(title, sub):
        lines.append(f"\n### {title}\n")
        lines.append("| group | slide-evals | seeds | accuracy (pooled) | accuracy per seed (mean ± sd) | macro-F1 (pooled) | balanced acc |")
        lines.append("|---|---|---|---|---|---|---|")
        res = {}
        for g, s in sub.groupby("scanner"):
            per = s.groupby("seed").apply(lambda x: (x.true == x.pred).mean())
            acc = (s.true == s.pred).mean()
            f1 = f1_score(s.true, s.pred, average="macro"); ba = balanced_accuracy_score(s.true, s.pred)
            lines.append(f"| {g} | {len(s)} | {s.seed.nunique()} | {acc:.3f} | {per.mean():.3f} ± {per.std():.3f} | {f1:.3f} | {ba:.3f} |")
            res[g] = dict(n=int(len(s)), acc=round(float(acc), 4), acc_per_seed_mean=round(float(per.mean()), 4),
                          acc_per_seed_sd=round(float(per.std()), 4), macro_f1=round(float(f1), 4), balanced_acc=round(float(ba), 4))
        out[title] = res

    block("All test slides, by scanner", d)
    new = d[d.cohort.str.contains("new", case=False) | d.scanner.isin(["AT2", "GT450"])]
    if new.scanner.nunique() > 1:
        block("New-pull slides only (both scanners present), by scanner", new)
    lines.append("\n### Per-class recall by scanner (pooled over seeds; n = slide-evals)\n")
    scanners = ["GT450", "AT2", "old-cohort"] + sorted(x for x in set(d.scanner) if x.startswith("no-metadata"))
    scanners = [s for s in scanners if s in set(d.scanner)]
    lines.append("| class | " + " | ".join(f"{s} recall (n)" for s in scanners) + " |")
    lines.append("|---|" + "---|" * len(scanners))
    rec = {}
    for c in class_names:
        cells, rec[c] = [], {}
        for s in scanners:
            x = d[(d.true == c) & (d.scanner == s)]
            r = (x.pred == c).mean() if len(x) else np.nan
            cells.append(f"{r:.2f} ({len(x)})" if len(x) else "– (0)")
            rec[c][s] = dict(recall=None if len(x) == 0 else round(float(r), 4), n=int(len(x)))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    out["per_class_recall_by_scanner"] = rec
    gaps = []
    if "GT450" in scanners and ("AT2" in scanners or "old-cohort" in scanners):
        ref = "AT2" if "AT2" in scanners else "old-cohort"
        for c in class_names:
            a, b = rec[c]["GT450"], rec[c][ref]
            if a["n"] >= 10 and b["n"] >= 10:
                gaps.append((c, a["recall"] - b["recall"], min(a["n"], b["n"])))
        if gaps:
            w = np.array([g[2] for g in gaps], float); dlt = np.array([g[1] for g in gaps])
            lines.append(f"\nWithin-class recall gap GT450 minus {ref}, classes with >= 10 slide-evals in both: "
                         f"weighted mean {np.average(dlt, weights=w):+.3f}; per class " +
                         ", ".join(f"{c} {g:+.2f}" for c, g, _ in gaps))
            out["within_class_gap_GT450_minus_ref"] = dict(ref=ref, weighted_mean=round(float(np.average(dlt, weights=w)), 4),
                                                           per_class={c: round(float(g), 4) for c, g, _ in gaps})
    lines.append("\nHow to read it: the overall accuracy by scanner mixes scanner with subtype mix and era. "
                 "The per-class rows and the within-class gap are the like-for-like comparison.")
    return "\n".join(lines), out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="foundation_models/hoptimus0_hats2", help="dir holding seed_<N>/ run dirs")
    ap.add_argument("--seeds", default="442-449")
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--sampled", action="store_true", help="score with the trainer's patch sampling instead of full slides")
    ap.add_argument("--workers", type=int, default=16, help="DataLoader worker processes reading feature files in parallel")
    ap.add_argument("--out", default="data/hats2/scanner_eval")
    ap.add_argument("--combine", nargs="*", default=None, metavar="DIR",
                    help="skip scoring; merge the per-seed prediction tables of these output dirs into --out and summarise")
    ap.add_argument("--external", action="store_true",
                    help="EXTERNAL test: score every slide of --external-cohort/--external-scanner in --external-master with each "
                         "run's model (use with the OLD model's runs, e.g. --runs foundation_models/hoptimus0_multiseed --seeds 442-451)")
    ap.add_argument("--external-master", default="data/combined/combined_master.csv")
    ap.add_argument("--external-h5", default="data/combined/features_merged")
    ap.add_argument("--external-cohort", default="hats2_new")
    ap.add_argument("--external-scanner", default="AT2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, names = [], None
    if a.external:
        for s in seeds_arg(a.seeds):
            run = os.path.join(a.runs, f"seed_{s}")
            if not os.path.exists(os.path.join(run, "best_model.pt")):
                print(f"  seed {s}: no best_model.pt, skipped"); continue
            d, names = score_external(run, a.gpu, a.workers, a.external_master, a.external_h5, a.external_cohort, a.external_scanner)
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
        fresh = d[~d["in_old_patient"]]
        lines = [f"# OLD model on {a.external_cohort}/{a.external_scanner} slides ({d.seed.nunique()} seeds, {len(d)} slide-evaluations)\n",
                 f"all slides: accuracy {(d.true == d.pred).mean():.3f}; patients unseen by the old model: {len(fresh)} slide-evals, "
                 f"accuracy {(fresh.true == fresh.pred).mean():.3f}\n", "\n| class | recall all (n) | recall unseen patients (n) |", "|---|---|---|"]
        for c in names:
            x, y = d[d.true == c], fresh[fresh.true == c]
            lines.append(f"| {c} | {(x.pred == c).mean():.2f} ({len(x)}) | {(y.pred == c).mean() if len(y) else float('nan'):.2f} ({len(y)}) |")
        md = "\n".join(lines)
        open(os.path.join(a.out, "summary.md"), "w").write(md + "\n")
        print(md)
        return
    if a.combine is not None:
        for dd in a.combine:
            f = os.path.join(dd, "test_predictions.csv")
            if os.path.exists(f):
                parts.append(pd.read_csv(f))
            else:
                print(f"  {dd}: no prediction table, skipped")
        d = pd.concat(parts, ignore_index=True)
        names = [c[2:] for c in d.columns if c.startswith("p_")]
        d.to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
        md, js = summarize(d, names)
        head = f"# HATS 2.0 test performance by scanner ({d.seed.nunique()} seeds, {len(d)} slide-evaluations)\n"
        open(os.path.join(a.out, "summary.md"), "w").write(head + md + "\n")
        json.dump(js, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        print(head + md)
        return
    for s in seeds_arg(a.seeds):
        run = os.path.join(a.runs, f"seed_{s}")
        if not os.path.exists(os.path.join(run, "best_model.pt")):
            print(f"  seed {s}: no best_model.pt, skipped"); continue
        d, names = score_seed(run, a.gpu, a.sampled, a.workers)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(os.path.join(a.out, "test_predictions.csv"), index=False)
    md, js = summarize(d, names)
    head = f"# HATS 2.0 test performance by scanner ({d.seed.nunique()} seeds, {len(d)} slide-evaluations, " \
           f"{'sampled' if a.sampled else 'full-slide'} scoring)\n"
    open(os.path.join(a.out, "summary.md"), "w").write(head + md + "\n")
    json.dump(js, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(head + md)
    print(f"\n-> {a.out}/test_predictions.csv, summary.md, summary.json")


if __name__ == "__main__":
    main()

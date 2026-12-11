"""Orchestrator.  python main.py --mode synthetic|real  [--quick]

Runs every phase in-process (no os.system), stops loudly on failure, and writes:
  outputs/<mode>/figures/*.png, tables/*.csv, report.md, report.html, run_log.json
"""
import argparse, json, pickle, sys, time
from pathlib import Path
import pandas as pd

from config import ROOT, StrategyParams, SyntheticParams, ResearchParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--quick", action="store_true", help="fewer placebo/bootstrap draws (smoke test)")
    ap.add_argument("--passthrough", type=float, default=None, help="synthetic only: planted effect size (0 = null world)")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. null")
    ap.add_argument("--skip-download", action="store_true", help="real mode: reuse cached data/")
    ap.add_argument("--audit-only", action="store_true", help="write the next-close execution ledger and tail attribution")
    ap.add_argument("--reviewed-acceptance", action="store_true", help="evaluate all research gates on the reviewed real cache")
    ap.add_argument("--supplier-membership", type=Path, help="audit membership CSV keyed to return-panel identifiers")
    ap.add_argument("--price-evidence", type=Path, help="directory of Yahoo daily chart JSON snapshots for missing supplier marks")
    args = ap.parse_args()
    if args.reviewed_acceptance:
        if args.audit_only or args.supplier_membership or args.price_evidence or args.tag not in ("", "reviewed"):
            ap.error("--reviewed-acceptance uses the reviewed dataset and its standard repaired price panel")
        args.mode, args.tag, args.skip_download = "real", "reviewed", True
    if args.price_evidence and (not args.audit_only or args.mode != "real"):
        ap.error("--price-evidence requires --mode real --audit-only")
    if args.supplier_membership and not args.audit_only:
        ap.error("--supplier-membership requires --audit-only")

    p, rp = StrategyParams(), ResearchParams()
    if args.quick:
        rp.n_placebo, rp.n_bootstrap = 30, 400
    out = ROOT / "outputs" / (args.mode + (f"_{args.tag}" if args.tag else ""))
    for sub in ("figures", "tables", "data"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

    log(f"Phase 1-2: data + supply-chain graph  (mode={args.mode})")
    if args.mode == "synthetic":
        from synthetic import generate
        ds = generate(SyntheticParams(), passthrough=args.passthrough)
    else:
        import data_ingestion, nlp_pipeline
        datadir = out / "data"
        if args.tag == "reviewed" and args.skip_download and not (datadir/"dataset.pkl").exists():
            from reviewed_relationships import rebuild
            source = ROOT/"outputs/real/data"
            rebuild(pd.read_pickle(source/"dataset.pkl"), source/"sec-edgar-filings", out)
        if args.tag and args.skip_download and not (datadir / "dataset.pkl").exists():
            datadir = ROOT / "outputs" / "real" / "data"
        ds = data_ingestion.load_or_build(datadir, skip_download=args.skip_download, log=log)
    reviewed = ds.get("meta", {}).get("relationship_method") == "reviewed issuer clauses v1"
    if args.reviewed_acceptance:
        if not reviewed:
            raise ValueError("Reviewed relationship provenance missing from dataset")
        import hypotheses
        from price_evidence import restore_marks
        ds["returns_sup"], _ = restore_marks(ds["returns_sup"], ROOT/"outputs/real_reconciliation")
        hypotheses.run(ds, out/"hypotheses", p, acceptance=True)
        log("Testing direct positive supplier exposure as a separate eighth candidate")
        hypotheses.run(ds, out/"linked_challenger", p, acceptance=True, linked_challenger=True)
        log(f"Research criteria written to {out/'hypotheses'/'acceptance.csv'}")
        return
    if args.audit_only:
        import audit
        membership = pd.read_csv(args.supplier_membership) if args.supplier_membership else None
        if args.price_evidence:
            from price_evidence import restore_marks
            ds["returns_sup"], repairs = restore_marks(ds["returns_sup"], args.price_evidence)
            (out/"audit").mkdir(exist_ok=True)
            repairs.to_csv(out/"audit"/"return_repairs.csv", index=False)
        audit.run(ds, p, out / "audit", membership)
        log(f"Audit written to {out/'audit'}")
        return
    log("Phase 3-4: signal, neutralisation, backtest, statistics")
    import research
    if args.mode == "real":
        from price_evidence import restore_marks
        corrected, repairs = restore_marks(ds["returns_sup"], ROOT / "outputs" / "real_reconciliation")
        ds = dict(ds, returns_sup=corrected)
        repairs.to_csv(out / "tables" / "return_repairs.csv", index=False)
    res = research.run_all(ds, p, rp, log=log)
    log("Phase 5: figures")
    import visuals
    figs = visuals.build_all(res, ds, p, rp, str(out / "figures"))
    log(f"  {len(figs)} figures written")
    log("Phase 6: supplier short, long and reversal hypotheses")
    import hypotheses
    res["hypothesis_ranking"] = hypotheses.run(ds, out / "hypotheses", p, acceptance=reviewed)
    log("Phase 7: report")
    import report
    report.write(res, ds, p, rp, figs, out)
    log(f"Done. Open {out/'report.html'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:           # fail loudly: never print "success" after an error
        print(f"PIPELINE FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        raise

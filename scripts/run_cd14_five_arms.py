"""Run all five preregistered arms (A, A0, B, B0, C) on cached Stage 1 folds.

Uses strictly donor-disjoint leave-one-fold-out cross-validation over the folds present in
results/stage1_cache/generations.parquet (zero donor overlap enforced via splits.check_no_donor_leak).
Trains Arm C (`ExpressionDecoder` with shipped [32, 32, 32] architecture) strictly on out-of-fold
African-prior cached Stage 1 outputs and evaluates all 5 arms on held-out test folds.

Usage:
    python scripts/run_cd14_five_arms.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_audit import config, decoder, metrics, prompts, splits  # noqa: E402
from cellgemma_audit.arms import ARMS  # noqa: E402


def main() -> int:
    npz = np.load(ROOT / "results" / "pairs" / "burkina_pairs.npz", allow_pickle=True)
    gen = pd.read_parquet(ROOT / "results" / "stage1_cache" / "generations.parquet")
    bundle = decoder.load_decoder(config.PRIMARY_WESTERN_DECODER)

    genes = [str(g).upper() for g in npz["genes"].tolist()]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    west_deltas = {g.upper(): float(v) for g, v in bundle.mean_deltas.items()}
    prior_map = {str(lbl): npz["african_prior_deltas"][i] for i, lbl in enumerate(npz["african_prior_labels"])}
    idx_by_rid = {str(r): i for i, r in enumerate(npz["run_ids"])}

    # Index cached Stage 1 texts by (run_id, prior_type).
    cache_by_key: dict[tuple[str, str], list[str]] = {}
    for (rid, ptype), grp in gen.groupby(["run_id", "prior_type"]):
        grp = grp.sort_values("sample_idx")
        cache_by_key[(str(rid), str(ptype))] = grp["raw_text"].astype(str).tolist()

    # Keep runs that have both western and african cached Stage 1 outputs.
    paired_rids = sorted(
        rid
        for rid in gen["run_id"].astype(str).unique()
        if (rid, "western") in cache_by_key and (rid, "african") in cache_by_key and rid in idx_by_rid
    )
    folds_present = sorted({int(npz["folds"][idx_by_rid[r]]) for r in paired_rids})
    print(f"Paired cached runs: {len(paired_rids)} across folds {folds_present}")
    if len(folds_present) < 2:
        raise SystemExit("Need at least 2 cached folds to train Arm C out-of-fold without donor leakage.")

    rows: list[dict] = []
    for test_fold in folds_present:
        test_rids = [r for r in paired_rids if int(npz["folds"][idx_by_rid[r]]) == test_fold]
        train_rids = [r for r in paired_rids if int(npz["folds"][idx_by_rid[r]]) != test_fold]

        # Enforce zero donor leakage explicitly.
        fold_obj = splits.Fold(
            index=test_fold,
            train_idx=np.array([idx_by_rid[r] for r in train_rids], dtype=np.int64),
            test_idx=np.array([idx_by_rid[r] for r in test_rids], dtype=np.int64),
            train_donors=tuple(sorted({str(npz["donors"][idx_by_rid[r]]) for r in train_rids})),
            test_donors=tuple(sorted({str(npz["donors"][idx_by_rid[r]]) for r in test_rids})),
        )
        splits.check_no_donor_leak(fold_obj)

        # Assemble Arm C training data strictly from out-of-fold donors.
        tr_feats, tr_targs, tr_base, tr_rids = [], [], [], []
        for rid in train_rids:
            i = idx_by_rid[rid]
            f_i = int(npz["folds"][i])
            ct = str(npz["cell_types"][i])
            ctrl = npz["control"][i]
            obs = npz["perturbed"][i]
            afr_deltas = {g: float(v) for g, v in zip(genes, prior_map[f"{f_i}||{ct}"])}
            base = prompts.mean_shift_baseline(ctrl, genes, afr_deltas)
            obs_res = obs - base
            for s_idx, text in enumerate(cache_by_key[(rid, "african")]):
                up, down = decoder.parse_genes(text, gene_to_idx)
                if not (up or down):
                    continue
                f_mat, b_vec, g_idxs = decoder.decoder_features(up, down, gene_to_idx, base)
                tr_feats.append(f_mat)
                tr_base.append(b_vec)
                tr_targs.append(obs_res[g_idxs])
                tr_rids.append(np.full(len(g_idxs), f"{rid}__s{s_idx}", dtype=object))

        X_tr = np.concatenate(tr_feats, axis=0)
        y_tr = np.concatenate(tr_targs, axis=0)
        b_tr = np.concatenate(tr_base, axis=0)
        r_tr = np.concatenate(tr_rids, axis=0)
        print(f"  Fold {test_fold}: training Arm C on {len(train_rids)} out-of-fold donors ({len(y_tr):,} gene entries)...", flush=True)
        arm_c_model, hist = decoder.train_decoder(
            X_tr,
            y_tr,
            b_tr,
            hidden_dims=bundle.hidden_dims,
            run_ids=r_tr,
            epochs=200,
            seed=config.SEED + test_fold,
        )
        print(f"    Arm C trained -> final_loss={hist['final_loss']:.4f} (n_runs_cosine={hist['n_runs_cosine']})", flush=True)

        # Evaluate all 5 arms on held-out test_rids.
        for rid in test_rids:
            i = idx_by_rid[rid]
            donor = str(npz["donors"][i])
            ct = str(npz["cell_types"][i])
            ctrl = npz["control"][i]
            obs = npz["perturbed"][i]
            obs_lfc = obs - ctrl

            west_base = prompts.mean_shift_baseline(ctrl, genes, west_deltas)
            afr_deltas = {g: float(v) for g, v in zip(genes, prior_map[f"{test_fold}||{ct}"])}
            afr_base = prompts.mean_shift_baseline(ctrl, genes, afr_deltas)

            arm_configs = {
                "A0": ([""], west_base, bundle.model),
                "B0": ([""], afr_base, bundle.model),
                "A": (cache_by_key[(rid, "western")], west_base, bundle.model),
                "B": (cache_by_key[(rid, "african")], afr_base, bundle.model),
                "C": (cache_by_key[(rid, "african")], afr_base, arm_c_model),
            }
            for arm_key, (texts, base, dec_model) in arm_configs.items():
                assert arm_key in ARMS
                lfcs, ps, ss, p50s, nsrs = [], [], [], [], []
                for txt in texts:
                    _, pred_lfc = decoder.reconstruct(txt, genes, ctrl, base, dec_model)
                    lfcs.append(pred_lfc)
                    ps.append(metrics.pearson_delta(pred_lfc, obs_lfc))
                    ss.append(metrics.sign_accuracy(pred_lfc, obs_lfc))
                    p50s.append(metrics.precision_at_k(pred_lfc, obs_lfc, k=config.TOP_K_DEG))
                    nsrs.append(metrics.normalised_signal_recovery(pred_lfc, obs_lfc, base - ctrl))
                mvals = {
                    "pearson_delta": float(np.nanmean(ps)),
                    "sign_accuracy": float(np.nanmean(ss)),
                    "precision_at_50": float(np.nanmean(p50s)),
                    "normalised_signal_recovery": float(np.nanmean(nsrs)),
                    "rank_stability": metrics.rank_stability(lfcs, k=config.TOP_K_DEG) if len(lfcs) >= 2 else float("nan"),
                }
                for mname, val in mvals.items():
                    rows.append(
                        {
                            "run_id": rid,
                            "fold": test_fold,
                            "donor": donor,
                            "cell_type": ct,
                            "arm": arm_key,
                            "metric": mname,
                            "value": val,
                        }
                    )

    out_dir = ROOT / "results" / "arms"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "cd14_five_arms.parquet", index=False)
    df.to_csv(out_dir / "cd14_five_arms.csv", index=False)
    print(f"\nWrote {len(df)} metric rows -> {out_dir / 'cd14_five_arms.parquet'}")

    piv = df.pivot_table(index="arm", columns="metric", values="value", aggfunc="mean")
    print("\n=== Mean Across All 8 Paired CD14_Mono Runs (Folds 0 & 1) ===")
    print(piv[["pearson_delta", "sign_accuracy", "precision_at_50", "normalised_signal_recovery", "rank_stability"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

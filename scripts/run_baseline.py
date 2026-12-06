"""CLI runner for the INF8245AE Perturb-seq baseline ladder."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from knockdown.cv import CV_SCHEMES, SplitResult
from knockdown.models.base import PerturbModel
from knockdown.models.shrunk_mean import AnchorMeanModel, WeightedShrunkMeanModel
from knockdown.paths import get_project_root
from knockdown.runner import (
    append_experiment_row,
    append_submission_row,
    fit_predict_test,
    load_data_bundle,
    run_cv,
    write_test_submission,
)


def _build_factory(
    step: int,
    extra_weight: float = 0.5,
) -> tuple[str, str, Callable[[], PerturbModel]]:
    if step == 0:
        return "step0_anchor_mean", "CrossLineMean", AnchorMeanModel
    if step == 1:
        return "step1_weighted_shrunk_mean", "WeightedShrunkMean", WeightedShrunkMeanModel
    if step == 2:
        from knockdown.models.ridge_translation import CrossLineRidgeModel

        return "step2_cross_line_ridge", "MultiOutputRidge", CrossLineRidgeModel
    if step == 3:
        from knockdown.models.matrix_factorization import MaskedALSModel

        return (
            f"step3_masked_als_w{extra_weight:.2f}",
            "MatrixFactorization",
            lambda: MaskedALSModel(extra_line_weight=extra_weight),
        )
    if step == 4:
        from knockdown.models.bayesian_gp import MultiTaskBayesianGPModel

        return "step4_multitask_bayesian_gp", "BayesianGP", MultiTaskBayesianGPModel
    if step == 5:
        from knockdown.models.kernel_ridge import BayesianPairwiseKernelGPModel

        return "step5_pairwise_kernel_gp", "BayesianKernelGP", BayesianPairwiseKernelGPModel
    if step == 6:
        from knockdown.models.gbdt_residual import LatentResidualGBDTModel

        return "step6_latent_residual_lgbm", "LatentGBDT", LatentResidualGBDTModel
    if step == 7:
        from knockdown.models.residual_mlp import PearsonResidualMLPModel

        return "step7_pearson_mlp_ensemble", "DeepEnsembleMLP", PearsonResidualMLPModel
    if step == 8:
        from knockdown.models.bayesian_gp import SixLineBayesianGPModel

        return "step8_sixline_bayesian_gp", "SixLineBayesianGP", SixLineBayesianGPModel
    if step == 9:
        from knockdown.models.residual_mlp import SixLinePearsonMLPModel

        return "step9_sixline_pearson_mlp", "SixLineDeepEnsembleMLP", SixLinePearsonMLPModel
    if step == 10:
        from knockdown.models.kernel_ridge import SharpPairwiseKernelGPModel

        return "step10_sharp_pairwise_gp", "SharpPairwiseGP", SharpPairwiseKernelGPModel
    if step == 11:
        from knockdown.models.residual_mlp import PureAuxResNetModel

        return "step11_pure_aux_resnet", "PureAuxResNet", PureAuxResNetModel
    if step == 13:
        from knockdown.models.residual_mlp import PureAuxResNetModel

        return (
            "step13_tg_prior_aux_resnet",
            "TGPriorAuxResNet",
            lambda: PureAuxResNetModel(use_tg_prior=True),
        )
    if step == 15:
        from knockdown.models.bayesian_gp import SubspaceBayesianGPModel

        return "step15_subspace_bayesian_gp", "SubspaceBayesianGP", SubspaceBayesianGPModel
    raise ValueError(f"Unsupported step {step}; expected 0..11, 13, or 15.")


def _format_result(res: SplitResult) -> str:
    lines_str = ", ".join(f"{k}:{v:.4f}" for k, v in res.per_line.items())
    k_str = ", ".join(f"k={k}:{v:.4f}" for k, v in res.per_k_scored.items())
    return (
        f"[{res.scheme}] mean={res.mean_pearson:.5f} (std={res.fold_std:.5f}, "
        f"n={res.n_eval_rows}) | {lines_str} | {k_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Perturb-seq baseline ladder steps.")
    parser.add_argument(
        "--step",
        type=int,
        nargs="+",
        default=[0, 1],
        help="Baseline step(s) to run (0=Anchor, 1=WeightedShrunkMean, 2=Ridge, 3=ALS).",
    )
    parser.add_argument(
        "--cv",
        nargs="+",
        default=list(CV_SCHEMES),
        choices=list(CV_SCHEMES),
        help="CV schemes to evaluate.",
    )
    parser.add_argument(
        "--extra-lines",
        default="source_only",
        choices=["source_only", "none"],
        help="Whether HCT116/HEK293T are used as source predictors or excluded.",
    )
    parser.add_argument(
        "--extra-weight",
        type=float,
        default=0.25,
        help="Reconstruction loss weight for extra_line rows in Step 3.",
    )
    parser.add_argument(
        "--save-sub",
        action="store_true",
        help="Refit the final requested step on full train and write validated submission.",
    )
    parser.add_argument(
        "--sub-name",
        type=str,
        default=None,
        help="Optional submission filename under submissions/.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Skip appending rows to experiments/registry.csv and submissions/registry.csv.",
    )
    args = parser.parse_args()

    include_extra = args.extra_lines != "none"
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"

    last_exp_id = ""
    last_primary_cv = 0.0
    last_tag = ""

    for step in args.step:
        tag, family, factory = _build_factory(step, extra_weight=args.extra_weight)
        full_tag = f"{tag}_{args.extra_lines}"
        print(f"\n=== Running {full_tag} ===")

        results: dict[str, SplitResult] = {}
        for scheme in args.cv:
            res, _, _ = run_cv(
                bundle=bundle,
                model_factory=factory,
                scheme=scheme,
                include_extra_lines=include_extra,
                save_oof_dir=oof_dir,
                exp_tag=full_tag,
            )
            results[scheme] = res
            print(" ", _format_result(res))

            if not args.no_log:
                exp_id = append_experiment_row(
                    title=f"{tag} ({args.extra_lines})",
                    model_family=family,
                    cv_scheme=scheme,
                    cv_pearson=res.mean_pearson,
                    script="scripts/run_baseline.py",
                    notes=f"per_line={res.per_line}; per_k={res.per_k_scored}",
                )
                last_exp_id = exp_id

        primary_scheme = "cross_line_5fold" if "cross_line_5fold" in results else args.cv[0]
        last_primary_cv = results[primary_scheme].mean_pearson
        last_tag = full_tag

    if args.save_sub:
        last_step = args.step[-1]
        _, _, factory = _build_factory(last_step, extra_weight=args.extra_weight)
        sub_filename = args.sub_name or f"SUB-00{last_step}_{last_tag}.csv"
        test_preds = fit_predict_test(bundle, factory, include_extra_lines=include_extra)
        out_path, report = write_test_submission(bundle, test_preds, sub_filename)
        print(f"\nSaved validated submission: {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if not args.no_log:
            append_submission_row(
                exp_id=last_exp_id or "EXP-001",
                filename=sub_filename,
                cv_pearson=last_primary_cv,
                notes=f"{last_tag}; constant_rows={report['n_constant_rows']}",
            )


if __name__ == "__main__":
    main()

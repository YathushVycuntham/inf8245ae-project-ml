"""Step 3: Weighted Masked Low-Rank Matrix Factorization (ALS) across lines and genes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from knockdown.data import EXTRA_LINES, SCORED_LINES
from knockdown.models.base import ALL_LINES, ModelContext, SourceLookup, impute_source_matrix
from knockdown.models.shrunk_mean import AnchorMeanModel


def _fit_masked_als(
    mat: np.ndarray,
    weight_mat: np.ndarray,
    rank: int,
    reg: float,
    n_iters: int = 18,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve weighted masked matrix factorization ``mat ~ U @ V.T``.

    Parameters
    ----------
    mat:
        Shape ``(n_rows, n_cols)`` with 0 where unobserved (mask encoded in ``weight_mat``).
    weight_mat:
        Non-negative weights of shape ``(n_rows, n_cols)``; 0 for missing entries.
    rank:
        Latent rank ``R``.
    reg:
        L2 regularization on factor matrices ``U`` and ``V``.
    """
    n_rows, n_cols = mat.shape
    rng = np.random.default_rng(seed)

    # Initialize V from thin SVD of zero-filled weighted matrix for deterministic convergence.
    weighted_init = mat * np.sqrt(np.maximum(weight_mat, 0.0))
    u_init, s_init, vt_init = np.linalg.svd(weighted_init, full_matrices=False)
    r_eff = min(rank, len(s_init))
    u = np.zeros((n_rows, rank), dtype=np.float64)
    v = np.zeros((n_cols, rank), dtype=np.float64)
    u[:, :r_eff] = u_init[:, :r_eff] * np.sqrt(s_init[:r_eff])[None, :]
    v[:, :r_eff] = vt_init[:r_eff, :].T * np.sqrt(s_init[:r_eff])[None, :]
    if r_eff < rank:
        u[:, r_eff:] = rng.normal(0.0, 0.01, size=(n_rows, rank - r_eff))
        v[:, r_eff:] = rng.normal(0.0, 0.01, size=(n_cols, rank - r_eff))

    eye_r = reg * np.eye(rank, dtype=np.float64)
    wy = weight_mat * mat

    for _ in range(n_iters):
        # Update all columns V[j] via BLAS matmul for (n_cols, R*R) Gram matrices.
        rhs_v = wy.T @ u  # (n_cols, R)
        u_outer_flat = (u[:, :, None] * u[:, None, :]).reshape(n_rows, rank * rank)
        gram_v = (weight_mat.T @ u_outer_flat).reshape(n_cols, rank, rank) + eye_r[None, :, :]
        v = np.linalg.solve(gram_v, rhs_v[:, :, None])[:, :, 0]

        # Update all rows U[i] via BLAS matmul.
        rhs_u = wy @ v  # (n_rows, R)
        v_outer_flat = (v[:, :, None] * v[:, None, :]).reshape(n_cols, rank * rank)
        gram_u = (weight_mat @ v_outer_flat).reshape(n_rows, rank, rank) + eye_r[None, :, :]
        u = np.linalg.solve(gram_u, rhs_u[:, :, None])[:, :, 0]

    return u, v


class MaskedALSModel:
    """Step 3: Weighted Masked Low-Rank Matrix Factorization over (line x gene) x target_gene.

    Unfolds all training perturbations into ``(6_lines * (500_scored + r_aux_svd)) x N_genes``:
    - Scored genes per line carry ``n_cells`` reliability weights; ``extra_line`` rows are
      scaled by ``extra_line_weight`` to prevent cross-lab subspace skew.
    - Auxiliary 6,046-gene context enters via truncated SVD factors per line (fit strictly
      inside ``meta_tr``), allowing target-gene factors ``V`` to borrow full-transcriptome signal.
    """

    name = "step3_masked_als"

    def __init__(
        self,
        rank: int = 64,
        reg: float = 20.0,
        n_iters: int = 12,
        tau_weight: float = 30.0,
        extra_line_weight: float = 0.25,
        aux_svd_dim: int = 64,
        aux_weight: float = 0.25,
        anchor_blend: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.rank = rank
        self.reg = reg
        self.n_iters = n_iters
        self.tau_weight = tau_weight
        self.extra_line_weight = extra_line_weight
        self.aux_svd_dim = aux_svd_dim
        self.aux_weight = aux_weight
        self.anchor_blend = anchor_blend
        self.seed = seed

        self._anchor = AnchorMeanModel()
        self._line_offset: dict[str, int] = {}
        self._gene_to_col: dict[str, int] = {}
        self._u_scored: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._v_genes: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._line_rms: dict[str, float] = {}
        self._n_scored: int = 0

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> MaskedALSModel:
        self._anchor.fit(meta_tr, x_tr, context)
        lookup = SourceLookup(meta_tr)
        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        n_scored = y_sc.shape[1]
        self._n_scored = n_scored

        # Identify auxiliary (non-scored) columns for context SVD block.
        scored_set = set(context.scored_col_idx.tolist())
        aux_idx = np.array([i for i in range(x_tr.shape[1]) if i not in scored_set], dtype=np.int64)

        # Compute auxiliary SVD projection strictly on train_idx rows.
        x_aux_proj = np.zeros((len(meta_tr), 0), dtype=np.float64)
        r_aux = 0
        if self.aux_svd_dim > 0 and len(aux_idx) > 0:
            x_aux = impute_source_matrix(x_tr[:, aux_idx], fill_values=0.0)
            x_aux_mean = np.mean(x_aux, axis=0, keepdims=True)
            x_aux_c = x_aux - x_aux_mean
            # Fast randomized-style thin SVD via eigendecomposition or np.linalg.svd
            # Use covariance along smaller dim or direct svd (n_tr <= 8500, p_aux=6046 -> ~2s?
            # Faster: randomized SVD via sklearn!)
            from sklearn.utils.extmath import randomized_svd

            r_aux = min(self.aux_svd_dim, min(x_aux_c.shape) - 1)
            u_a, s_a, _ = randomized_svd(x_aux_c, n_components=r_aux, random_state=self.seed)
            # Standardize projections to roughly match scored-gene scale.
            x_aux_proj = u_a * s_a[None, :]
            aux_rms = float(np.sqrt(np.mean(x_aux_proj ** 2)))
            sc_rms = float(np.sqrt(np.nanmean(y_sc ** 2)))
            if aux_rms > 1e-12:
                x_aux_proj = x_aux_proj * (sc_rms / aux_rms)

        # Determine active lines and unique training target_genes.
        active_lines = [line for line in ALL_LINES if lookup.line_rows.get(line)]
        if self.extra_line_weight <= 0.0:
            active_lines = [line for line in active_lines if line in SCORED_LINES]

        unique_genes = sorted(lookup.by_gene.keys())
        self._gene_to_col = {g: j for j, g in enumerate(unique_genes)}
        n_genes = len(unique_genes)

        # Compute per-line RMS on scored genes so lines contribute on balanced amplitude,
        # then rescale predictions back by target line RMS.
        self._line_rms = {}
        for line in active_lines:
            rows = lookup.line_rows[line]
            rms = float(np.sqrt(np.nanmean(y_sc[rows] ** 2))) if rows else 1.0
            self._line_rms[line] = max(rms, 1e-6)

        block_height = n_scored + r_aux
        n_total_rows = len(active_lines) * block_height
        mat = np.zeros((n_total_rows, n_genes), dtype=np.float64)
        weight_mat = np.zeros((n_total_rows, n_genes), dtype=np.float64)
        self._line_offset = {}

        extra_set = set(EXTRA_LINES)
        for l_idx, line in enumerate(active_lines):
            row_start = l_idx * block_height
            self._line_offset[line] = row_start
            line_scale = self._line_rms[line]
            gamma = self.extra_line_weight if line in extra_set else 1.0

            for tr_row in lookup.line_rows[line]:
                gene = str(meta_tr.loc[tr_row, "target_gene"])
                g_col = self._gene_to_col[gene]
                nc = float(meta_tr.loc[tr_row, "n_cells"])
                w_obs = gamma * (nc / (nc + self.tau_weight))

                # Scored genes block
                vec_sc = y_sc[tr_row] / line_scale
                valid = ~np.isnan(vec_sc)
                mat[row_start : row_start + n_scored, g_col] = np.where(valid, vec_sc, 0.0)
                weight_mat[row_start : row_start + n_scored, g_col] = np.where(valid, w_obs, 0.0)

                # Auxiliary SVD block
                if r_aux > 0:
                    mat[row_start + n_scored : row_start + block_height, g_col] = (
                        x_aux_proj[tr_row] / line_scale
                    )
                    weight_mat[row_start + n_scored : row_start + block_height, g_col] = (
                        w_obs * self.aux_weight
                    )

        u_all, v_all = _fit_masked_als(
            mat=mat,
            weight_mat=weight_mat,
            rank=self.rank,
            reg=self.reg,
            n_iters=self.n_iters,
            seed=self.seed,
        )
        self._u_scored = u_all
        self._v_genes = v_all
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        anchor_preds = self._anchor.predict(meta_query)
        preds = np.empty((len(meta_query), self._n_scored), dtype=np.float64)

        for i, (t_line, gene) in enumerate(zip(meta_query["line"], meta_query["target_gene"])):
            target_line = str(t_line)
            target_gene = str(gene)
            row_start = self._line_offset.get(target_line)
            g_col = self._gene_to_col.get(target_gene)

            if row_start is None or g_col is None:
                preds[i] = anchor_preds[i]
                continue

            u_block = self._u_scored[row_start : row_start + self._n_scored]
            als_pred = (u_block @ self._v_genes[g_col]) * self._line_rms[target_line]
            preds[i] = (1.0 - self.anchor_blend) * als_pred + self.anchor_blend * anchor_preds[i]

        return preds

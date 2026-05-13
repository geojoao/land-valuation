"""
EM Geospatial v3 — incorpora 3 melhorias acordadas:

1. Features novas:
   - log1p(area_total_ha) por fazenda (sinal intra-muni real)
   - log_area_rel_muni = log(area_fazenda / muni_mean_area)
   - vti_neighbor_{min,medio,max}: VTI dos K=10 municípios mais próximos
     ponderados por kernel gaussiano (exclui o próprio muni)

2. M-Step com restrição de média (substitui shrinkage α):
   pred_i = calib_i * VTI_MEDIO / mean(calib_i)
   — mean(pred) == VTI_MEDIO exato, sem hiperparâmetro.

3. Validação espacial honesta:
   KMeans em centróides municipais → 5 blocos espaciais → GroupKFold
   mantém munis adjacentes no mesmo fold. Reportamos *ambos* CVs.

Uso: uv run python em_improved_v3.py
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely import wkb as shapely_wkb
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades
# ─────────────────────────────────────────────────────────────────────────────
def safe_mape(y_true, y_pred, eps_rel=1e-3):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    thresh = eps_rel * np.median(np.abs(y_true))
    mask = np.abs(y_true) > max(thresh, 1.0)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def extract_lon_lat(v):
    if v is None:
        return np.nan, np.nan
    try:
        if isinstance(v, memoryview):
            v = bytes(v)
        p = shapely_wkb.loads(v)
        return p.x, p.y
    except Exception:
        return np.nan, np.nan


# ─────────────────────────────────────────────────────────────────────────────
# 1. Carga e saneamento
# ─────────────────────────────────────────────────────────────────────────────
def load_and_clean():
    df_terras = pd.read_parquet("df_final.parquet")
    df_vti = pd.read_csv("munis_vti.csv")
    df_vti_geral = df_vti[df_vti["TIPOLOGIA"] == "Geral"].copy()
    df = pd.merge(df_terras, df_vti_geral, on="ID_TERRA", how="inner")
    df["muni_key"] = df["NOME_MUNICIPIO"] + "|" + df["SIGLA_UF"]

    mask_valid = (
        df["VTI_MEDIO"].gt(0)
        & df["VTI_MINIMO"].gt(0)
        & df["VTI_MAXIMO"].gt(0)
        & df["VTI_MINIMO"].lt(df["VTI_MEDIO"])
        & df["VTI_MEDIO"].lt(df["VTI_MAXIMO"])
    )
    df = df[mask_valid].copy()

    coords = df["pt_ref"].apply(
        lambda v: pd.Series(extract_lon_lat(v), index=["lon", "lat"])
    )
    df = pd.concat([df, coords], axis=1)
    df = df.dropna(subset=["lat", "lon"]).copy()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Features
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df, k_neighbors=10, kernel_sigma_deg=1.0):
    """Constrói feature_cols (M-Step) e e_step_feature_cols (E-Step).

    Novidades v3:
      - log_area_total_ha: por fazenda (intra-muni)
      - log_area_rel_muni: log(area / muni_mean_area), por fazenda
      - vti_neighbor_*: VTI dos K munis mais próximos (kernel gaussiano)
    """
    mapbiomas_cols = [c for c in df.columns if c.startswith("mapbiomas_") and c.endswith("_ha")]
    soil_cols = [c for c in df.columns if c.startswith("soil_texture_") and c.endswith("_ha")]
    second_crop_cols = [c for c in df.columns if c.startswith("second_crop_") and c.endswith("_ha")]
    irrigation_cols = [c for c in df.columns if c.startswith("irrigation_") and c.endswith("_ha")]
    area_cols = mapbiomas_cols + soil_cols + second_crop_cols + irrigation_cols

    prop_cols = []
    for col in area_cols:
        prop_col = col.replace("_ha", "_prop")
        df[prop_col] = df[col] / df["area_total_ha"].clip(lower=1e-6)
        prop_cols.append(prop_col)

    # Features existentes
    df["log_mean_area_fazenda_muni"] = np.log1p(
        df.groupby("muni_key")["area_total_ha"].transform("mean")
    )
    df["log_dist_porto"] = np.log1p(df["dist_porto_km"])
    df["maturidade_mediana"] = df["maturidade_mediana"].fillna(0)
    df["consolidacao"] = df["consolidacao"].fillna(0)

    # ── NOVAS features de área ─────────────────────────────────────────────────
    df["log_area_total_ha"] = np.log1p(df["area_total_ha"])
    muni_mean_area = df.groupby("muni_key")["area_total_ha"].transform("mean").clip(lower=1e-3)
    df["log_area_rel_muni"] = np.log(df["area_total_ha"].clip(lower=1e-3) / muni_mean_area)

    # ── NOVAS features de vizinhança (kernel gaussiano sobre munis) ────────────
    muni_geo = (
        df.groupby("muni_key")
        .agg(lat=("lat", "mean"), lon=("lon", "mean"),
             VTI_MIN=("VTI_MINIMO", "first"),
             VTI_MED=("VTI_MEDIO", "first"),
             VTI_MAX=("VTI_MAXIMO", "first"))
        .reset_index()
    )

    coords = muni_geo[["lon", "lat"]].values
    tree = cKDTree(coords)
    K = min(k_neighbors + 1, len(coords))  # +1 because self is included; we'll drop it
    dists, idxs = tree.query(coords, k=K)

    # Drop self (first column, distance 0)
    dists = dists[:, 1:]
    idxs = idxs[:, 1:]

    weights = np.exp(-(dists ** 2) / (2 * kernel_sigma_deg ** 2))
    weights = weights / weights.sum(axis=1, keepdims=True).clip(1e-12)

    vti_min_arr = muni_geo["VTI_MIN"].values
    vti_med_arr = muni_geo["VTI_MED"].values
    vti_max_arr = muni_geo["VTI_MAX"].values

    nbr_min = np.einsum("ij,ij->i", weights, vti_min_arr[idxs])
    nbr_med = np.einsum("ij,ij->i", weights, vti_med_arr[idxs])
    nbr_max = np.einsum("ij,ij->i", weights, vti_max_arr[idxs])

    muni_geo["log_vti_neighbor_min"] = np.log1p(nbr_min)
    muni_geo["log_vti_neighbor_med"] = np.log1p(nbr_med)
    muni_geo["log_vti_neighbor_max"] = np.log1p(nbr_max)

    df = df.merge(
        muni_geo[["muni_key", "log_vti_neighbor_min", "log_vti_neighbor_med", "log_vti_neighbor_max"]],
        on="muni_key",
        how="left",
    )

    # Feature sets
    feature_cols = (
        prop_cols
        + ["log_mean_area_fazenda_muni", "log_dist_porto",
           "maturidade_mediana", "consolidacao",
           "lat", "lon",
           # novas
           "log_area_total_ha", "log_area_rel_muni",
           "log_vti_neighbor_min", "log_vti_neighbor_med", "log_vti_neighbor_max"]
    )

    # E-Step: apenas variáveis de fazenda — sem variáveis municipais.
    # Importante: NÃO incluir log_area_total_ha nem log_area_rel_muni.
    # O target do E-Step é VTI_MEDIO (constante por muni) → features que variam
    # *dentro* do muni só adicionam ruído à regressão entre-munis. Essas features
    # são usadas apenas no M-Step (target já calibrado e heterogêneo).
    muni_vars = {"lat", "lon",
                 "log_mean_area_fazenda_muni",
                 "log_vti_neighbor_min", "log_vti_neighbor_med", "log_vti_neighbor_max"}
    intra_muni_only = {"log_area_total_ha", "log_area_rel_muni"}
    e_step_feature_cols = [f for f in feature_cols
                           if f not in muni_vars and f not in intra_muni_only]

    return df, feature_cols, e_step_feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# 3. Spatial blocks (KMeans em centróides municipais)
# ─────────────────────────────────────────────────────────────────────────────
def build_spatial_blocks(df, n_blocks=5):
    muni_centroids = df.groupby("muni_key")[["lat", "lon"]].mean().reset_index()
    km = KMeans(n_clusters=n_blocks, random_state=SEED, n_init=10)
    muni_centroids["spatial_block"] = km.fit_predict(muni_centroids[["lat", "lon"]].values)
    df = df.merge(muni_centroids[["muni_key", "spatial_block"]], on="muni_key", how="left")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Distribution fitting (mantém v2)
# ─────────────────────────────────────────────────────────────────────────────
LOGNORM_S_BOUNDS = (0.05, 2.5)
WEIBULL_K_BOUNDS = (1.0, 10.0)


def fit_dist_to_quantiles(q_low, q_med, q_high, dist_name, probs):
    q_obs = np.array([q_low, q_med, q_high])
    if np.any(q_obs <= 0) or q_low >= q_med or q_med >= q_high:
        return None, np.inf
    p_lo, p_mid, p_hi = probs

    if dist_name == "normal":
        sigma0 = max((q_high - q_low) / (stats.norm.ppf(p_hi) - stats.norm.ppf(p_lo)), 1.0)
        x0, bounds = [q_med, sigma0], [(None, None), (1.0, None)]
        ppf_fn = lambda p, par: stats.norm.ppf(p, loc=par[0], scale=par[1])
    elif dist_name == "lognorm":
        s0 = (np.log(q_high) - np.log(q_low)) / (stats.norm.ppf(p_hi) - stats.norm.ppf(p_lo))
        s0 = float(np.clip(s0, *LOGNORM_S_BOUNDS))
        x0, bounds = [s0, q_med], [LOGNORM_S_BOUNDS, (1.0, None)]
        ppf_fn = lambda p, par: stats.lognorm.ppf(p, s=par[0], scale=par[1], loc=0)
    elif dist_name == "gumbel_r":
        scale0 = max((q_high - q_low) / (stats.gumbel_r.ppf(p_hi) - stats.gumbel_r.ppf(p_lo)), 1.0)
        loc0 = q_med - stats.gumbel_r.ppf(p_mid) * scale0
        x0, bounds = [loc0, scale0], [(None, None), (1.0, None)]
        ppf_fn = lambda p, par: stats.gumbel_r.ppf(p, loc=par[0], scale=par[1])
    elif dist_name == "weibull":
        c0 = 2.0
        scale0 = max(q_med / (np.log(2) ** (1.0 / c0)), 1.0)
        x0, bounds = [c0, scale0], [WEIBULL_K_BOUNDS, (1.0, None)]
        ppf_fn = lambda p, par: stats.weibull_min.ppf(p, c=par[0], scale=par[1], loc=0)
    else:
        return None, np.inf

    def objective(params):
        try:
            q_th = ppf_fn(probs, params)
            if np.any(~np.isfinite(q_th)) or np.any(q_th <= 0):
                return 1e10
            return float(np.sum((np.log(q_th) - np.log(q_obs)) ** 2))
        except Exception:
            return 1e10

    try:
        res = minimize(objective, x0, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-14})
        if res.fun < 1e9:
            return list(res.x), float(res.fun)
        return None, np.inf
    except Exception:
        return None, np.inf


def select_best_dist(dist_results, q_low, q_med, q_high):
    valid = {k: v for k, v in dist_results.items() if v[0] is not None and v[1] < 1e9}
    if not valid:
        return None, None, np.inf
    asym = (q_high - q_med) / (q_med - q_low) if (q_med - q_low) > 0 else 2.0
    tier1 = {}
    if "lognorm" in valid:
        tier1["lognorm"] = valid["lognorm"][1]
    if "normal" in valid and asym < 1.3:
        tier1["normal"] = valid["normal"][1]
    if tier1:
        t1_best = min(tier1, key=tier1.get)
    else:
        t1_best = min(valid, key=lambda k: valid[k][1])
    best_dist = t1_best
    best_rss = valid[t1_best][1]
    best_params = valid[t1_best][0]
    for dn in ("gumbel_r", "weibull"):
        if dn in valid and valid[dn][1] < best_rss * 0.20:
            best_dist, best_rss, best_params = dn, valid[dn][1], valid[dn][0]
    return best_dist, best_params, best_rss


def get_ppf(dist_name, params):
    if dist_name == "normal":
        return lambda p: stats.norm.ppf(p, loc=params[0], scale=params[1])
    if dist_name == "lognorm":
        return lambda p: stats.lognorm.ppf(p, s=params[0], scale=params[1], loc=0)
    if dist_name == "gumbel_r":
        return lambda p: stats.gumbel_r.ppf(p, loc=params[0], scale=params[1])
    if dist_name == "weibull":
        return lambda p: stats.weibull_min.ppf(p, c=params[0], scale=params[1], loc=0)
    return None


def estimate_tail_prob(vti_min, vti_med, vti_max):
    if vti_min <= 0 or vti_max <= 0 or vti_med <= 0 or vti_max <= vti_min:
        return np.array([0.05, 0.50, 0.95])
    R = vti_max / vti_min
    p_lo = float(np.clip(0.295 * (R ** -0.95), 0.01, 0.20))
    return np.array([p_lo, 0.50, 1.0 - p_lo])


def fit_muni_distributions(df_model, probs_default=np.array([0.03, 0.50, 0.97])):
    DIST_REGISTRY = ["normal", "lognorm", "gumbel_r", "weibull"]
    records = []
    for muni_key, grp in df_model.groupby("muni_key"):
        q_low = grp["VTI_MINIMO"].iloc[0]
        q_med = grp["VTI_MEDIO"].iloc[0]
        q_high = grp["VTI_MAXIMO"].iloc[0]
        probs_muni = probs_default
        results = {}
        for dn in DIST_REGISTRY:
            params, rss = fit_dist_to_quantiles(q_low, q_med, q_high, dn, probs_muni)
            results[dn] = (params, rss)
        bd, bp, br = select_best_dist(results, q_low, q_med, q_high)
        records.append(dict(muni_key=muni_key, q_low=q_low, q_med=q_med, q_high=q_high,
                            probs=probs_muni, best_dist=bd, best_params=bp, best_rss=br))
    muni_dist = pd.DataFrame(records)
    return muni_dist


# ─────────────────────────────────────────────────────────────────────────────
# 5. M-Step com RESTRIÇÃO DE MÉDIA (substitui shrinkage α)
# ─────────────────────────────────────────────────────────────────────────────
def calibrate_mean_constrained(pred_raw, dist_name, params, q_low, q_med, q_high,
                               probs, alpha=1.0):
    """Mapeia ranks → PPF, reescala para mean(calib) == q_med (VTI_MEDIO),
    e aplica shrinkage α para controlar amplificação de ruído.

    Composição:
      1. ranks intra-muni → PPF da distribuição → calib_i (extremos clipados)
      2. reescala multiplicativa: calib_i ← calib_i · q_med / mean(calib_i)
         (mean exatamente igual a VTI_MEDIO)
      3. shrinkage α: target_i = α·calib_i + (1-α)·q_med
         (mean preservado: α·q_med + (1-α)·q_med = q_med)

    α controla a amplitude intra-muni admitida; com α=1 a calibração é aplicada
    integralmente (mas com restrição de média exata, diferente do v2 onde
    α=1 não preservava a média).
    """
    n = len(pred_raw)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([q_med])

    p_lo, _, p_hi = probs
    ranks = stats.rankdata(pred_raw, method="average")
    emp_q = p_lo + (ranks - 1.0) * (p_hi - p_lo) / (n - 1.0)
    emp_q = np.clip(emp_q, 1e-6, 1 - 1e-6)

    ppf_fn = get_ppf(dist_name, params)
    try:
        calib = ppf_fn(emp_q)
        calib = np.clip(calib, q_low, q_high)
    except Exception:
        return np.full(n, q_med)

    # Reescala multiplicativa: mean(calib) == q_med
    cur_mean = float(np.mean(calib))
    if cur_mean > 0:
        calib = calib * (q_med / cur_mean)
    # Re-clip + re-rescale (uma iteração de Sinkhorn-lite)
    calib = np.clip(calib, q_low, q_high)
    cur_mean2 = float(np.mean(calib))
    if cur_mean2 > 0:
        calib = calib * (q_med / cur_mean2)

    # Shrinkage α (preserva mean exatamente)
    if alpha < 1.0:
        calib = alpha * calib + (1.0 - alpha) * q_med
    return calib


def apply_calibration(df_model, muni_dist, pred_col, alpha=1.0):
    lookup = {
        r["muni_key"]: (r["best_dist"], r["best_params"], r["q_low"], r["q_med"],
                        r["q_high"], r["probs"])
        for _, r in muni_dist.iterrows() if r["best_params"] is not None
    }
    out = pd.Series(np.nan, index=df_model.index, dtype=float)
    n_calib = n_fb = 0
    for muni_key, grp in df_model.groupby("muni_key"):
        idx = grp.index
        if len(grp) < 3 or muni_key not in lookup:
            out.loc[idx] = grp["VTI_MEDIO"].values
            n_fb += len(grp)
        else:
            dn, dp, ql, qm, qh, pr = lookup[muni_key]
            out.loc[idx] = calibrate_mean_constrained(
                grp[pred_col].values, dn, dp, ql, qm, qh, pr, alpha=alpha
            )
            n_calib += len(grp)
    return out.values, n_calib, n_fb, lookup


# ─────────────────────────────────────────────────────────────────────────────
# 6. Pipeline + avaliação (CV duplo: por muni e espacial)
# ─────────────────────────────────────────────────────────────────────────────
LGB_PARAMS = dict(
    objective="regression", metric="rmse",
    n_estimators=2000, learning_rate=0.04, num_leaves=63,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=20, reg_alpha=0.1, reg_lambda=0.2,
    verbose=-1, random_state=SEED,
)


def _safe_expm1(x, log_cap=20.0):
    """expm1 com clip — evita overflow em predições extremas (x>~700)."""
    return np.expm1(np.clip(x, -log_cap, log_cap))


def estep_ridge_oof(df_model, e_step_feature_cols, groups, n_splits=5):
    """E-Step: Ridge OOF + treino full. Retorna predição full-data."""
    X = df_model[e_step_feature_cols].values
    y = np.log1p(df_model["VTI_MEDIO"].values)

    # Cap log target ao maior valor observado para clip de predições wild
    y_max = float(np.max(y))
    log_cap = y_max + 2.0  # margem de segurança

    oof = np.zeros(len(df_model))
    cv = GroupKFold(n_splits=n_splits)
    for tr, val in cv.split(X, y, groups):
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X[tr])
        Xs_val = scaler.transform(X[val])
        rd = Ridge(alpha=10.0)
        rd.fit(Xs_tr, y[tr])
        oof[val] = rd.predict(Xs_val)

    scaler_full = StandardScaler()
    Xs = scaler_full.fit_transform(X)
    rd_full = Ridge(alpha=10.0)
    rd_full.fit(Xs, y)
    pred_full = rd_full.predict(Xs)

    return _safe_expm1(oof, log_cap), _safe_expm1(pred_full, log_cap)


def final_lgb_oof(df_model, feature_cols, target, groups, n_splits=5):
    X = df_model[feature_cols].values
    y = np.log1p(target)
    log_cap = float(np.max(y)) + 2.0
    oof = np.zeros(len(df_model))
    cv = GroupKFold(n_splits=n_splits)
    for tr, val in cv.split(X, y, groups):
        mdl = lgb.LGBMRegressor(**LGB_PARAMS)
        mdl.fit(
            X[tr], y[tr],
            eval_set=[(X[val], y[val])],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(False)]
        )
        oof[val] = mdl.predict(X[val])
    return _safe_expm1(oof, log_cap)


def report_metrics(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mape = safe_mape(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"  {name:50s} R2={r2:+.3f}  MAPE={mape:.3f}  MAE={mae:8.0f}")
    return dict(name=name, r2=r2, mape=mape, mae=mae)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("EM v3 — features novas + restrição de média + spatial CV")
    print("=" * 80)

    df = load_and_clean()
    print(f"\nFazendas: {len(df):,} | Munis: {df['muni_key'].nunique()}")

    df, feature_cols, e_step_feature_cols = build_features(df)
    print(f"Features M-Step: {len(feature_cols)} | E-Step: {len(e_step_feature_cols)}")

    df = build_spatial_blocks(df, n_blocks=5)
    block_counts = df.groupby("spatial_block")["muni_key"].nunique()
    print(f"Spatial blocks (munis por bloco): {block_counts.values.tolist()}")

    # feature_cols já contém lat/lon — não duplicar no slice
    keep_extras = ["VTI_MINIMO", "VTI_MEDIO", "VTI_MAXIMO",
                   "muni_key", "ID_TERRA", "spatial_block"]
    cols_keep = list(dict.fromkeys(feature_cols + keep_extras))  # preserva ordem, deduplica
    df_model = df[cols_keep].dropna(subset=feature_cols + ["VTI_MEDIO"]).copy().reset_index(drop=True)
    print(f"Após dropna nas features: {len(df_model):,} fazendas")

    groups_muni = df_model["muni_key"].values
    groups_spatial = df_model["spatial_block"].values
    y_med = df_model["VTI_MEDIO"].values

    # ── E-Step ────────────────────────────────────────────────────────────────
    print("\n[E-Step Ridge — CV por muni]")
    e_oof_muni, e_full = estep_ridge_oof(df_model, e_step_feature_cols, groups_muni)
    report_metrics("Ridge E-Step OOF (CV-muni) vs VTI_MEDIO", y_med, e_oof_muni)

    print("\n[E-Step Ridge — CV espacial]")
    e_oof_spatial, _ = estep_ridge_oof(df_model, e_step_feature_cols, groups_spatial)
    report_metrics("Ridge E-Step OOF (CV-spatial) vs VTI_MEDIO", y_med, e_oof_spatial)

    df_model["pred_estep"] = e_full

    # CV intra-muni do E-Step (sanity check do efeito das novas features)
    cv_intra_estep = (
        df_model.groupby("muni_key")["pred_estep"]
        .apply(lambda x: x.std() / x.mean() if x.mean() > 0 else 0)
        .median()
    )
    print(f"  CV intra-muni do E-Step (mediana): {cv_intra_estep:.3f} "
          f"(v2 reportava ~0.01)")

    # ── M-Step: distribuições ────────────────────────────────────────────────
    print("\n[M-Step: ajuste de distribuições por muni]")
    muni_dist = fit_muni_distributions(df_model)
    print(muni_dist["best_dist"].value_counts().to_string())

    # ── Sweep de α com restrição de média sob CV-muni e CV-spatial ──────────
    print("\n[Sweep α (restrição de média + shrinkage) — OOF para escolher α*]")
    print(f"  {'α':>4s} {'CV-intra':>10s} {'R²(muni)':>10s} {'MAE(muni)':>10s} "
          f"{'R²(spatial)':>12s} {'MAE(spatial)':>13s}")
    sweep_records = []
    alphas = [0.2, 0.4, 0.6, 0.8, 1.0]
    for a in alphas:
        target_a, _, _, _ = apply_calibration(df_model, muni_dist, "pred_estep", alpha=a)
        cv_intra = (
            pd.Series(target_a, index=df_model.index)
            .groupby(df_model["muni_key"])
            .apply(lambda x: x.std() / x.mean() if x.mean() > 0 else 0)
            .median()
        )
        oof_m = final_lgb_oof(df_model, feature_cols, target_a, groups_muni)
        oof_s = final_lgb_oof(df_model, feature_cols, target_a, groups_spatial)
        r2_m = r2_score(y_med, oof_m); mae_m = mean_absolute_error(y_med, oof_m)
        r2_s = r2_score(y_med, oof_s); mae_s = mean_absolute_error(y_med, oof_s)
        print(f"  {a:4.1f} {cv_intra:10.3f} {r2_m:+10.3f} {mae_m:10.0f} "
              f"{r2_s:+12.3f} {mae_s:13.0f}")
        sweep_records.append(dict(alpha=a, cv_intra=cv_intra,
                                  r2_muni=r2_m, mae_muni=mae_m,
                                  r2_spatial=r2_s, mae_spatial=mae_s))
    sweep_df = pd.DataFrame(sweep_records)
    best_alpha = float(sweep_df.loc[sweep_df["r2_muni"].idxmax(), "alpha"])
    print(f"\n  α* (maximiza R² CV-muni): {best_alpha}")

    # ── Calibração final com α* ─────────────────────────────────────────────
    target_calib, n_c, n_fb, lookup = apply_calibration(
        df_model, muni_dist, "pred_estep", alpha=best_alpha
    )
    df_model["target_calib"] = target_calib

    mean_check = df_model.groupby("muni_key").agg(
        mean_calib=("target_calib", "mean"), vti_medio=("VTI_MEDIO", "first"),
    )
    rel_err = ((mean_check["mean_calib"] - mean_check["vti_medio"])
               / mean_check["vti_medio"]).abs()
    print(f"\n  Erro |mean(calib)-VTI_MEDIO|/VTI_MEDIO  "
          f"mediana={rel_err.median():.4f}  P95={rel_err.quantile(0.95):.4f}  "
          f"max={rel_err.max():.4f}")

    within = (
        (df_model["target_calib"] >= df_model["VTI_MINIMO"])
        & (df_model["target_calib"] <= df_model["VTI_MAXIMO"])
    ).mean()
    print(f"  Cobertura [VTI_MIN, VTI_MAX]: {within*100:.1f}%")

    # ── Modelo final completo + feature importance ─────────────────────────
    Xf = df_model[feature_cols].values
    yf = np.log1p(df_model["target_calib"].values)
    final_model = lgb.LGBMRegressor(**LGB_PARAMS)
    final_model.fit(Xf, yf, callbacks=[lgb.log_evaluation(False)])
    log_cap = float(np.max(yf)) + 2.0
    df_model["pred_vti_v3"] = _safe_expm1(final_model.predict(Xf), log_cap)

    fi_arr = np.asarray(final_model.feature_importances_)
    if len(fi_arr) == len(feature_cols):
        fi = pd.DataFrame({"feature": feature_cols, "importance": fi_arr})
        fi = fi.sort_values("importance", ascending=False).head(25)
        print("\nTop 25 features (LightGBM final):")
        for _, r in fi.iterrows():
            print(f"  {r['feature']:40s} {r['importance']:.0f}")
    else:
        print(f"  [aviso] feature_importances len={len(fi_arr)} vs feature_cols={len(feature_cols)}")

    # Comparação com baseline v2 (predições salvas)
    print("\n[Comparação com v2 — mesmo conjunto de fazendas]")
    df_v2 = pd.read_parquet("em_geospatial_predictions.parquet")
    df_join = df_model[["ID_TERRA", "VTI_MEDIO", "pred_vti_v3"]].merge(
        df_v2[["ID_TERRA", "pred_vti_em_final", "pred_vti_final"]],
        on="ID_TERRA", how="inner"
    )
    print(f"  Junção: {len(df_join):,} fazendas em comum")
    report_metrics("v2 pred_vti_final (full-data, otimista) vs VTI_MEDIO",
                   df_join["VTI_MEDIO"].values, df_join["pred_vti_final"].values)
    report_metrics("v2 pred_vti_em_final (full-data, otimista) vs VTI_MEDIO",
                   df_join["VTI_MEDIO"].values, df_join["pred_vti_em_final"].values)
    report_metrics("v3 pred_vti_v3 (full-data, otimista) vs VTI_MEDIO",
                   df_join["VTI_MEDIO"].values, df_join["pred_vti_v3"].values)
    print("  (full-data é otimista — comparação justa é OOF acima)")

    # Salvar
    df_export = df_model[
        ["ID_TERRA", "muni_key", "lat", "lon", "spatial_block",
         "VTI_MINIMO", "VTI_MEDIO", "VTI_MAXIMO",
         "pred_estep", "target_calib", "pred_vti_v3"]
    ]
    df_export.to_parquet("em_v3_predictions.parquet", index=False)
    print(f"\nExportado: em_v3_predictions.parquet ({len(df_export):,} linhas)")


if __name__ == "__main__":
    main()

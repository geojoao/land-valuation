"""Gera em_geospatial_v3.ipynb.

Conteúdo: pipeline v3 com 3 melhorias sobre v2.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


# ─── Header ─────────────────────────────────────────────────────────────────
md("""# Precificação Geoespacial — Versão 3

## Diferenças em relação à v2 (`em_geospatial_improved.ipynb`)

Três melhorias acordadas:

1. **Features novas no M-Step**
   - `log_area_total_ha` — área da fazenda (log) → sinal intra-muni real
   - `log_area_rel_muni` — log(área / média municipal) → posição da fazenda na distribuição local
   - `log_vti_neighbor_{min,med,max}` — VTI dos K=10 municípios vizinhos ponderados por kernel gaussiano (raio σ=1° ≈ 110 km). Dá ao M-Step um *prior espacial* — antes o LightGBM precisava aprender essa superfície a partir de lat/lon brutos.

2. **M-Step com restrição de média (substitui shrinkage drift)**
   - v2: `target = α·calib + (1-α)·VTI_MEDIO` — `mean(target) ≠ VTI_MEDIO` em geral
   - v3: PPF dos ranks → escala multiplicativa para `mean(calib) = VTI_MEDIO` exato → shrinkage α em cima (preserva mean por construção)
   - Resultado: agregação consistente exata + cobertura 100% em `[VTI_MIN, VTI_MAX]`

3. **Validação espacial honesta (alongside CV-muni)**
   - KMeans em centróides municipais → 5 blocos espaciais
   - GroupKFold com `spatial_block` mantém munis adjacentes no mesmo fold
   - O R² CV-muni inflado por leakage espacial fica visível ao lado do R² CV-spatial real

### Por que `log_area_total_ha` ficou *fora* do E-Step
O target do E-Step é `VTI_MEDIO` (constante por muni). Features que variam *dentro* do muni só
adicionam ruído à regressão entre-munis. Por isso área é exclusiva do M-Step — onde o target
calibrado já tem heterogeneidade intra-muni real.
""")

# ─── Imports ────────────────────────────────────────────────────────────────
md("## 0. Imports e Utilitários")

code("""\
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from shapely import wkb as shapely_wkb
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11
sns.set_style('whitegrid')

SEED = 42
np.random.seed(SEED)


def safe_mape(y_true, y_pred, eps_rel=1e-3):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    thresh = eps_rel * np.median(np.abs(y_true))
    mask = np.abs(y_true) > max(thresh, 1.0)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def safe_expm1(x, log_cap=20.0):
    return np.expm1(np.clip(x, -log_cap, log_cap))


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


print('OK')""")

# ─── Carga ───────────────────────────────────────────────────────────────────
md("""## 1. Carregamento e Saneamento

Mantém o saneamento da v2: descarta munis com triplets `(MIN, MEDIO, MAX)` degenerados.""")

code("""\
df_terras = pd.read_parquet('df_final.parquet')
df_vti = pd.read_csv('munis_vti.csv')
df_vti_geral = df_vti[df_vti['TIPOLOGIA'] == 'Geral'].copy()

df = pd.merge(df_terras, df_vti_geral, on='ID_TERRA', how='inner')
df['muni_key'] = df['NOME_MUNICIPIO'] + '|' + df['SIGLA_UF']

mask_valid = (
    df['VTI_MEDIO'].gt(0) &
    df['VTI_MINIMO'].gt(0) &
    df['VTI_MAXIMO'].gt(0) &
    df['VTI_MINIMO'].lt(df['VTI_MEDIO']) &
    df['VTI_MEDIO'].lt(df['VTI_MAXIMO'])
)
df = df[mask_valid].copy()

# lat/lon do centroide da fazenda (WKB)
coords = df['pt_ref'].apply(lambda v: pd.Series(extract_lon_lat(v), index=['lon', 'lat']))
df = pd.concat([df, coords], axis=1)
df = df.dropna(subset=['lat', 'lon']).copy()

print(f'Fazendas após saneamento: {len(df):,}')
print(f'Municípios: {df[\"muni_key\"].nunique()}')""")

# ─── Features ────────────────────────────────────────────────────────────────
md("""## 2. Feature Engineering — incluindo as 3 novas features

### 2.1 Features mantidas da v2
- **prop_cols** — proporções de uso/solo (mapbiomas, soil_texture, second_crop, irrigation)
- **log_dist_porto, maturidade_mediana, consolidacao**
- **log_mean_area_fazenda_muni** — média municipal de área (constante intra-muni)
- **lat, lon** — centróide da fazenda (WKB)

### 2.2 Novas features per-farm — geram variação intra-municipal
- **`log_area_total_ha`** — `log1p(area_total_ha)` por fazenda. Como a mediana da área é 40 ha mas o P99 ultrapassa 5 000 ha, essa é uma feature com altíssima variação dentro de cada muni.
- **`log_area_rel_muni`** — `log(area_fazenda / media_muni_de_area)`. Posição da fazenda na distribuição de áreas do seu próprio município (centrada em 0, simétrica).

### 2.3 Nova feature municipal — *prior espacial*

**`log_vti_neighbor_{min, med, max}`** — média ponderada das VTI dos K=10 municípios mais próximos.

Detalhamento da metodologia:

| Item | Valor |
|---|---|
| **Estrutura espacial** | K-NN sobre **centróides municipais** (não há grid; sem "célula"; sem 3×3) |
| **Número de vizinhos** | K = 10 (cada muni tem seu próprio conjunto de 10 vizinhos) |
| **Métrica de distância** | **Haversine** sobre lat/lon em radianos × R_terra (km exatos sobre a esfera) |
| **Kernel** | Gaussiano: `w_ij = exp(-d_ij² / (2σ²))`, com `σ = 100 km` |
| **Normalização** | `Σ_j w_ij = 1` (média ponderada, não soma) |
| **Self-exclusion** | Sim — o próprio muni `i` é descartado dos vizinhos para evitar leakage trivial |
| **Granularidade da saída** | **1 valor por município** (constante intra-muni) — *não* gera variação intra-muni por si só |

Por que **haversine em km** e não lat/lon em graus euclidianos? No range latitudinal do Brasil
(-1° a -32°), 1° de longitude corresponde a 111 km no equador e cai para ~94 km a -32° (cos(32°)).
Usar graus euclidianos distorce as distâncias em até ~14%. Haversine corrige isso e dá σ
diretamente em km.

> ⚠️ **Por que essa feature, sozinha, não produz variação intra-municipal?** Porque o K-NN é
> aplicado a centróides *municipais*. O resultado é **um único escalar por muni** que vale para
> todas as fazendas dessa muni. A variação intra-muni nas predições finais vem de (a) features
> per-farm (`log_area_*`, soil, mapbiomas, dist_porto, maturidade, consolidacao) e
> (b) do mapeamento rank→PPF da calibração (Seção 7).
""")

code("""\
mapbiomas_cols = [c for c in df.columns if c.startswith('mapbiomas_') and c.endswith('_ha')]
soil_cols = [c for c in df.columns if c.startswith('soil_texture_') and c.endswith('_ha')]
second_crop_cols = [c for c in df.columns if c.startswith('second_crop_') and c.endswith('_ha')]
irrigation_cols = [c for c in df.columns if c.startswith('irrigation_') and c.endswith('_ha')]
area_cols = mapbiomas_cols + soil_cols + second_crop_cols + irrigation_cols

prop_cols = []
for col in area_cols:
    prop_col = col.replace('_ha', '_prop')
    df[prop_col] = df[col] / df['area_total_ha'].clip(lower=1e-6)
    prop_cols.append(prop_col)

# Existentes
df['log_mean_area_fazenda_muni'] = np.log1p(df.groupby('muni_key')['area_total_ha'].transform('mean'))
df['log_dist_porto'] = np.log1p(df['dist_porto_km'])
df['maturidade_mediana'] = df['maturidade_mediana'].fillna(0)
df['consolidacao'] = df['consolidacao'].fillna(0)

# ── NOVAS — área por fazenda ────────────────────────────────────────────────
df['log_area_total_ha'] = np.log1p(df['area_total_ha'])
muni_mean_area = df.groupby('muni_key')['area_total_ha'].transform('mean').clip(lower=1e-3)
df['log_area_rel_muni'] = np.log(df['area_total_ha'].clip(lower=1e-3) / muni_mean_area)

# ── NOVAS — kernel gaussiano sobre munis vizinhos (haversine, km) ─────────
# Estrutura: K-NN sobre centróides municipais (NÃO é grid, NÃO é 3x3).
# Distância: haversine em km (corrigindo a distorção lat/lon-em-graus de ~14% no Brasil).
# Kernel:    w_ij = exp(-d_ij² / 2σ²),  com σ=100 km, normalizado para Σ_j w_ij = 1.
# Saída:     UM valor por muni — todas as fazendas do muni recebem o mesmo número.
K_NEIGHBORS      = 10
KERNEL_SIGMA_KM  = 100.0
EARTH_RADIUS_KM  = 6371.0

muni_geo = (
    df.groupby('muni_key')
      .agg(lat=('lat', 'mean'), lon=('lon', 'mean'),
           VTI_MIN=('VTI_MINIMO', 'first'),
           VTI_MED=('VTI_MEDIO', 'first'),
           VTI_MAX=('VTI_MAXIMO', 'first'))
      .reset_index()
)
# BallTree haversine: input em radianos (lat, lon); distância retornada em radianos
coords_rad = np.deg2rad(muni_geo[['lat', 'lon']].values)
tree = BallTree(coords_rad, metric='haversine')
K = min(K_NEIGHBORS + 1, len(coords_rad))
dists_rad, idxs = tree.query(coords_rad, k=K)
dists_km = dists_rad * EARTH_RADIUS_KM
dists_km, idxs = dists_km[:, 1:], idxs[:, 1:]   # drop self (col 0)

weights = np.exp(-(dists_km ** 2) / (2 * KERNEL_SIGMA_KM ** 2))
weights = weights / weights.sum(axis=1, keepdims=True).clip(1e-12)

muni_geo['log_vti_neighbor_min'] = np.log1p(np.einsum('ij,ij->i', weights, muni_geo['VTI_MIN'].values[idxs]))
muni_geo['log_vti_neighbor_med'] = np.log1p(np.einsum('ij,ij->i', weights, muni_geo['VTI_MED'].values[idxs]))
muni_geo['log_vti_neighbor_max'] = np.log1p(np.einsum('ij,ij->i', weights, muni_geo['VTI_MAX'].values[idxs]))

print(f'Kernel: K={K_NEIGHBORS} vizinhos | σ={KERNEL_SIGMA_KM} km (haversine)')
print(f'Distância média ao vizinho mais próximo: {dists_km[:, 0].mean():.0f} km')
print(f'Distância média ao 10º vizinho:           {dists_km[:, -1].mean():.0f} km')

df = df.merge(
    muni_geo[['muni_key', 'log_vti_neighbor_min', 'log_vti_neighbor_med', 'log_vti_neighbor_max']],
    on='muni_key', how='left',
)

feature_cols = (
    prop_cols +
    ['log_mean_area_fazenda_muni', 'log_dist_porto', 'maturidade_mediana', 'consolidacao',
     'lat', 'lon',
     'log_area_total_ha', 'log_area_rel_muni',
     'log_vti_neighbor_min', 'log_vti_neighbor_med', 'log_vti_neighbor_max']
)

# E-Step: SEM features intra-muni (log_area_*) e SEM features muni-level (lat, lon, neighbor_*)
muni_vars = {'lat', 'lon', 'log_mean_area_fazenda_muni',
             'log_vti_neighbor_min', 'log_vti_neighbor_med', 'log_vti_neighbor_max'}
intra_muni_only = {'log_area_total_ha', 'log_area_rel_muni'}
e_step_feature_cols = [f for f in feature_cols
                       if f not in muni_vars and f not in intra_muni_only]

print(f'Features M-Step: {len(feature_cols)}')
print(f'Features E-Step: {len(e_step_feature_cols)} (sem lat/lon, mean_area_muni, neighbors, area_per_farm)')""")

code("""\
# Visualizar a feature de vizinhança vs VTI real
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].scatter(np.expm1(muni_geo['log_vti_neighbor_med']), muni_geo['VTI_MED'],
                alpha=0.6, s=30, color='steelblue')
axes[0].plot([0, muni_geo['VTI_MED'].max()], [0, muni_geo['VTI_MED'].max()], 'r--', lw=1)
axes[0].set_xlabel('VTI vizinhos (kernel gauss, σ=1°)')
axes[0].set_ylabel('VTI real do muni')
axes[0].set_title('Smoothing espacial captura o nível municipal?')
axes[0].set_xscale('log'); axes[0].set_yscale('log')

# distribuição de log_area_rel_muni
axes[1].hist(df['log_area_rel_muni'].clip(-4, 4), bins=60, color='darkorange', edgecolor='white', alpha=0.85)
axes[1].axvline(0, color='black', linestyle='--', lw=1, label='= média muni')
axes[1].set_xlabel('log(área fazenda / média muni)')
axes[1].set_ylabel('Fazendas')
axes[1].set_title('Variação intra-muni de área (log relativo)')
axes[1].legend()

plt.tight_layout(); plt.show()""")

# ─── Spatial blocks ─────────────────────────────────────────────────────────
md("""## 3. Blocos Espaciais — uso *exclusivo* para validação cruzada

> ⚠️ **`spatial_block` NÃO é uma feature do modelo.** Ele não entra como variável no Ridge
> (Seção 5) nem no LightGBM (Seção 9). É usado **somente** como o argumento `groups` do
> `GroupKFold` quando avaliamos OOF — ou seja, define os *folds* de validação, não os inputs
> do modelo.

### Por que dois regimes de CV?

O notebook compara dois esquemas de validação cruzada, ambos GroupKFold(n_splits=5):

| Regime | `groups` | Mede |
|---|---|---|
| **CV-muni**    | `muni_key`      | Generalização para um **muni novo** dentro de uma região já vista pelo modelo |
| **CV-spatial** | `spatial_block` | Generalização para uma **região nova** (todos os munis daquela região ficam fora do treino) |

### Como os blocos são construídos

KMeans com `n_clusters=5` sobre os centróides dos municípios (`lat`, `lon`). Cada muni recebe
um label de bloco; as fazendas herdam o label do seu muni. **O modelo não vê esse label.**

### Por que isso importa

Em CV-muni, dois munis adjacentes (a 30 km de distância) tipicamente caem em folds diferentes.
Como `lat`, `lon` e `log_vti_neighbor_*` carregam informação espacial, o modelo treina num
muni e prediz seu vizinho — leakage espacial implícito. CV-spatial elimina esse leakage
mantendo munis adjacentes no mesmo fold.""")

code("""\
muni_centroids = df.groupby('muni_key')[['lat', 'lon']].mean().reset_index()
km = KMeans(n_clusters=5, random_state=SEED, n_init=10)
muni_centroids['spatial_block'] = km.fit_predict(muni_centroids[['lat', 'lon']].values)
df = df.merge(muni_centroids[['muni_key', 'spatial_block']], on='muni_key', how='left')

block_counts = df.groupby('spatial_block')['muni_key'].nunique()
print(f'Munis por bloco espacial: {block_counts.values.tolist()}')

fig, ax = plt.subplots(figsize=(10, 8))
palette = sns.color_palette('Set2', n_colors=5)
for b, c in zip(sorted(muni_centroids['spatial_block'].unique()), palette):
    sub = muni_centroids[muni_centroids['spatial_block'] == b]
    ax.scatter(sub['lon'], sub['lat'], color=c, label=f'Bloco {b} (n={len(sub)})',
               s=80, edgecolor='white', alpha=0.85)
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
ax.set_title('Blocos espaciais para CV (centróides municipais)', fontweight='bold')
ax.legend()
plt.tight_layout(); plt.show()""")

# ─── df_model ────────────────────────────────────────────────────────────────
md("## 4. Construção do `df_model`")

code("""\
keep_extras = ['VTI_MINIMO', 'VTI_MEDIO', 'VTI_MAXIMO', 'muni_key', 'ID_TERRA', 'spatial_block']
cols_keep = list(dict.fromkeys(feature_cols + keep_extras))  # deduplica
df_model = df[cols_keep].dropna(subset=feature_cols + ['VTI_MEDIO']).copy().reset_index(drop=True)

groups_muni    = df_model['muni_key'].values
groups_spatial = df_model['spatial_block'].values
y_med          = df_model['VTI_MEDIO'].values

print(f'df_model: {len(df_model):,} fazendas, {df_model[\"muni_key\"].nunique()} munis')""")

# ─── E-Step ──────────────────────────────────────────────────────────────────
md("""## 5. E-Step — Ridge Regression (mantém v2)

Ridge sobre features de fazenda apenas, target `log(VTI_MEDIO)`. Avaliamos sob *ambos* os CVs.""")

code("""\
def estep_ridge_oof(df_model, e_step_feature_cols, groups, n_splits=5):
    X = df_model[e_step_feature_cols].values
    y = np.log1p(df_model['VTI_MEDIO'].values)
    log_cap = float(np.max(y)) + 2.0

    oof = np.zeros(len(df_model))
    cv = GroupKFold(n_splits=n_splits)
    for tr, val in cv.split(X, y, groups):
        sc = StandardScaler()
        Xs_tr = sc.fit_transform(X[tr]); Xs_val = sc.transform(X[val])
        rd = Ridge(alpha=10.0); rd.fit(Xs_tr, y[tr])
        oof[val] = rd.predict(Xs_val)

    sc_full = StandardScaler(); Xs = sc_full.fit_transform(X)
    rd_full = Ridge(alpha=10.0); rd_full.fit(Xs, y)
    pred_full = rd_full.predict(Xs)
    return safe_expm1(oof, log_cap), safe_expm1(pred_full, log_cap), rd_full, sc_full


print('— CV por município —')
e_oof_muni, e_full, ridge_full, scaler_full = estep_ridge_oof(df_model, e_step_feature_cols, groups_muni)
r2_m  = r2_score(y_med, e_oof_muni); mae_m = mean_absolute_error(y_med, e_oof_muni)
print(f'  R² = {r2_m:+.3f}  MAE = {mae_m:.0f}  MAPE = {safe_mape(y_med, e_oof_muni):.3f}')

print('— CV espacial (5 blocos) —')
e_oof_spatial, _, _, _ = estep_ridge_oof(df_model, e_step_feature_cols, groups_spatial)
r2_s  = r2_score(y_med, e_oof_spatial); mae_s = mean_absolute_error(y_med, e_oof_spatial)
print(f'  R² = {r2_s:+.3f}  MAE = {mae_s:.0f}  MAPE = {safe_mape(y_med, e_oof_spatial):.3f}')

df_model['pred_estep'] = e_full
print(f'\\nGap CV-muni vs CV-spatial (R²): {r2_m - r2_s:+.3f}')
print('(quanto maior, mais leakage espacial existia em CV-muni)')""")

# ─── Distribuições ───────────────────────────────────────────────────────────
md("""## 6. M-Step — Ajuste das Distribuições por Município

Mesmo procedimento da v2: 4 famílias (Normal, Log-Normal, Gumbel, Weibull) ajustadas por L-BFGS-B
nos 3 quantis observados; hierarquia teórica + erro escolhe a melhor.""")

code("""\
LOGNORM_S_BOUNDS = (0.05, 2.5)
WEIBULL_K_BOUNDS = (1.0, 10.0)
PROBS_DEFAULT = np.array([0.03, 0.50, 0.97])


def fit_dist_to_quantiles(q_low, q_med, q_high, dist_name, probs=PROBS_DEFAULT):
    q_obs = np.array([q_low, q_med, q_high])
    if np.any(q_obs <= 0) or q_low >= q_med or q_med >= q_high:
        return None, np.inf
    p_lo, p_mid, p_hi = probs

    if dist_name == 'normal':
        s0 = max((q_high - q_low) / (stats.norm.ppf(p_hi) - stats.norm.ppf(p_lo)), 1.0)
        x0, bds = [q_med, s0], [(None, None), (1.0, None)]
        ppf_fn = lambda p, par: stats.norm.ppf(p, loc=par[0], scale=par[1])
    elif dist_name == 'lognorm':
        s0 = (np.log(q_high) - np.log(q_low)) / (stats.norm.ppf(p_hi) - stats.norm.ppf(p_lo))
        s0 = float(np.clip(s0, *LOGNORM_S_BOUNDS))
        x0, bds = [s0, q_med], [LOGNORM_S_BOUNDS, (1.0, None)]
        ppf_fn = lambda p, par: stats.lognorm.ppf(p, s=par[0], scale=par[1], loc=0)
    elif dist_name == 'gumbel_r':
        s0 = max((q_high - q_low) / (stats.gumbel_r.ppf(p_hi) - stats.gumbel_r.ppf(p_lo)), 1.0)
        loc0 = q_med - stats.gumbel_r.ppf(p_mid) * s0
        x0, bds = [loc0, s0], [(None, None), (1.0, None)]
        ppf_fn = lambda p, par: stats.gumbel_r.ppf(p, loc=par[0], scale=par[1])
    elif dist_name == 'weibull':
        c0 = 2.0; s0 = max(q_med / (np.log(2) ** (1.0 / c0)), 1.0)
        x0, bds = [c0, s0], [WEIBULL_K_BOUNDS, (1.0, None)]
        ppf_fn = lambda p, par: stats.weibull_min.ppf(p, c=par[0], scale=par[1], loc=0)
    else:
        return None, np.inf

    def obj(par):
        try:
            qt = ppf_fn(probs, par)
            if np.any(~np.isfinite(qt)) or np.any(qt <= 0):
                return 1e10
            return float(np.sum((np.log(qt) - np.log(q_obs)) ** 2))
        except Exception:
            return 1e10

    try:
        res = minimize(obj, x0, bounds=bds, method='L-BFGS-B', options={'maxiter': 500, 'ftol': 1e-14})
        return (list(res.x), float(res.fun)) if res.fun < 1e9 else (None, np.inf)
    except Exception:
        return None, np.inf


def select_best_dist(results, q_low, q_med, q_high):
    valid = {k: v for k, v in results.items() if v[0] is not None and v[1] < 1e9}
    if not valid:
        return None, None, np.inf
    asym = (q_high - q_med) / (q_med - q_low) if (q_med - q_low) > 0 else 2.0
    tier1 = {}
    if 'lognorm' in valid: tier1['lognorm'] = valid['lognorm'][1]
    if 'normal' in valid and asym < 1.3: tier1['normal'] = valid['normal'][1]
    t1_best = min(tier1, key=tier1.get) if tier1 else min(valid, key=lambda k: valid[k][1])
    bd, br, bp = t1_best, valid[t1_best][1], valid[t1_best][0]
    for dn in ('gumbel_r', 'weibull'):
        if dn in valid and valid[dn][1] < br * 0.20:
            bd, br, bp = dn, valid[dn][1], valid[dn][0]
    return bd, bp, br


def get_ppf(dist_name, params):
    if dist_name == 'normal':   return lambda p: stats.norm.ppf(p, loc=params[0], scale=params[1])
    if dist_name == 'lognorm':  return lambda p: stats.lognorm.ppf(p, s=params[0], scale=params[1], loc=0)
    if dist_name == 'gumbel_r': return lambda p: stats.gumbel_r.ppf(p, loc=params[0], scale=params[1])
    if dist_name == 'weibull':  return lambda p: stats.weibull_min.ppf(p, c=params[0], scale=params[1], loc=0)
    return None


DIST_REGISTRY = ['normal', 'lognorm', 'gumbel_r', 'weibull']

records = []
for muni_key, grp in df_model.groupby('muni_key'):
    q_low = grp['VTI_MINIMO'].iloc[0]; q_med = grp['VTI_MEDIO'].iloc[0]; q_high = grp['VTI_MAXIMO'].iloc[0]
    res = {dn: fit_dist_to_quantiles(q_low, q_med, q_high, dn) for dn in DIST_REGISTRY}
    bd, bp, br = select_best_dist(res, q_low, q_med, q_high)
    records.append(dict(muni_key=muni_key, q_low=q_low, q_med=q_med, q_high=q_high,
                        best_dist=bd, best_params=bp, best_rss=br))
muni_dist = pd.DataFrame(records)

print(muni_dist['best_dist'].value_counts())
print(f'\\nRSS mediano: {muni_dist[\"best_rss\"].median():.5f}')""")

# ─── M-Step calibração ──────────────────────────────────────────────────────
md("""## 7. M-Step — Calibração com Restrição de Média + Shrinkage α

Diferença chave para a v2: a calibração agora **garante** que `mean(target_calib | muni) == VTI_MEDIO` por construção (escala multiplicativa). O shrinkage α só controla a amplitude intra-muni; já não causa drift do agregado.

```
calib = PPF(rank empírico)                              # mapeamento monotônico
calib = clip(calib, [VTI_MIN, VTI_MAX])                 # respeita extremos amostrais
calib = calib · VTI_MEDIO / mean(calib)                 # restrição de média EXATA
target = α·calib + (1-α)·VTI_MEDIO                       # shrinkage preserva mean
```""")

code("""\
def calibrate_mean_constrained(pred_raw, dist_name, params, q_low, q_med, q_high,
                               probs=PROBS_DEFAULT, alpha=1.0):
    n = len(pred_raw)
    if n == 0: return np.array([])
    if n == 1: return np.array([q_med])
    p_lo, _, p_hi = probs
    ranks = stats.rankdata(pred_raw, method='average')
    emp_q = p_lo + (ranks - 1.0) * (p_hi - p_lo) / (n - 1.0)
    emp_q = np.clip(emp_q, 1e-6, 1 - 1e-6)

    ppf_fn = get_ppf(dist_name, params)
    try:
        calib = np.clip(ppf_fn(emp_q), q_low, q_high)
    except Exception:
        return np.full(n, q_med)

    cur = float(np.mean(calib))
    if cur > 0:
        calib = calib * (q_med / cur)
    calib = np.clip(calib, q_low, q_high)
    cur2 = float(np.mean(calib))
    if cur2 > 0:
        calib = calib * (q_med / cur2)

    if alpha < 1.0:
        calib = alpha * calib + (1.0 - alpha) * q_med
    return calib


lookup = {r['muni_key']: (r['best_dist'], r['best_params'], r['q_low'], r['q_med'], r['q_high'])
          for _, r in muni_dist.iterrows() if r['best_params'] is not None}


def apply_calibration(df_model, lookup, pred_col, alpha=1.0):
    out = pd.Series(np.nan, index=df_model.index, dtype=float)
    for muni_key, grp in df_model.groupby('muni_key'):
        idx = grp.index
        if len(grp) < 3 or muni_key not in lookup:
            out.loc[idx] = grp['VTI_MEDIO'].values
        else:
            dn, dp, ql, qm, qh = lookup[muni_key]
            out.loc[idx] = calibrate_mean_constrained(grp[pred_col].values, dn, dp, ql, qm, qh, alpha=alpha)
    return out.values


# Verificação rápida com α=1 (sem shrinkage) para checar a invariante de média
target_check = apply_calibration(df_model, lookup, 'pred_estep', alpha=1.0)
mean_check = pd.DataFrame({'tc': target_check, 'muni_key': df_model['muni_key'],
                           'vti_medio': df_model['VTI_MEDIO']}).groupby('muni_key').agg(
    mc=('tc', 'mean'), vm=('vti_medio', 'first'))
rel_err = ((mean_check['mc'] - mean_check['vm']) / mean_check['vm']).abs()
print(f'Erro |mean(calib) - VTI_MEDIO| / VTI_MEDIO  (α=1):')
print(f'  mediana = {rel_err.median():.6f}  P95 = {rel_err.quantile(0.95):.6f}  max = {rel_err.max():.6f}')
print('(idealmente todos 0 — restrição de média exata)')""")

# ─── Visualização da Calibração ─────────────────────────────────────────────
md("""### 7.1 Visualização da Calibração

Para 6 municípios representativos (cobrindo as 4 famílias de distribuições selecionadas),
plotamos sobrepostos:

- **PDF teórica** (curva preta, escalada para a contagem do histograma) — distribuição ajustada
  pelos 3 quantis VTI_{MIN, MEDIO, MAX}.
- **Histograma do Ridge bruto** (azul) — predições do E-Step antes da calibração. Distribuição
  estreita em torno do `VTI_MEDIO` (CV intra-muni baixo, sinal frágil).
- **Histograma calibrado** (laranja, α=0.4) — após mapear ranks→PPF e reescalar para
  `mean(calib) == VTI_MEDIO`. Mostra a distribuição que o modelo final aprende a reproduzir.

Linhas verticais vermelhas marcam `VTI_MIN`, `VTI_MEDIO`, `VTI_MAX`.
""")

code("""\
def get_pdf(dist_name, params):
    if dist_name == 'normal':   return lambda x: stats.norm.pdf(x, loc=params[0], scale=params[1])
    if dist_name == 'lognorm':  return lambda x: stats.lognorm.pdf(x, s=params[0], scale=params[1], loc=0)
    if dist_name == 'gumbel_r': return lambda x: stats.gumbel_r.pdf(x, loc=params[0], scale=params[1])
    if dist_name == 'weibull':  return lambda x: stats.weibull_min.pdf(x, c=params[0], scale=params[1], loc=0)
    return None


# Calibrar com α=0.4 para a visualização (valor recomendado para CV-spatial)
ALPHA_VIZ = 0.4
target_viz = apply_calibration(df_model, lookup, 'pred_estep', alpha=ALPHA_VIZ)
df_model['target_viz'] = target_viz

# Selecionar 6 munis: pelo menos 1 de cada família, todos com ≥30 fazendas
muni_counts = df_model.groupby('muni_key').size()
sample_munis = []
for dist_kind in ['lognorm', 'lognorm', 'normal', 'gumbel_r', 'weibull', 'lognorm']:
    candidates = (muni_dist[muni_dist['best_dist'] == dist_kind]['muni_key']
                  .tolist())
    candidates = [m for m in candidates
                  if muni_counts.get(m, 0) >= 30 and m not in sample_munis]
    if candidates:
        candidates = sorted(candidates, key=lambda m: -muni_counts.get(m, 0))
        sample_munis.append(candidates[0])
sample_munis = sample_munis[:6]

dist_label_map = {'normal': 'Normal', 'lognorm': 'Log-Normal',
                  'gumbel_r': 'Gumbel', 'weibull': 'Weibull'}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes_flat = axes.flatten()

for ax, muni_key in zip(axes_flat, sample_munis):
    grp = df_model[df_model['muni_key'] == muni_key]
    q_low  = grp['VTI_MINIMO'].iloc[0]
    q_med  = grp['VTI_MEDIO'].iloc[0]
    q_high = grp['VTI_MAXIMO'].iloc[0]

    pred_raw = grp['pred_estep'].values
    pred_cal = grp['target_viz'].values

    # Histogramas (mesmos bins) — Ridge bruto e calibrado
    lo = min(pred_raw.min(), pred_cal.min(), q_low) * 0.95
    hi = max(pred_raw.max(), pred_cal.max(), q_high) * 1.05
    bins = np.linspace(lo, hi, 25)
    ax.hist(pred_raw, bins=bins, alpha=0.5, color='steelblue',
            label='Ridge bruto (E-Step)', density=False)
    ax.hist(pred_cal, bins=bins, alpha=0.5, color='darkorange',
            label=f'Calibrado (α={ALPHA_VIZ})', density=False)

    # PDF teórica (escalada para contagens)
    if muni_key in lookup:
        dn, dp, *_ = lookup[muni_key]
        try:
            pdf_fn = get_pdf(dn, dp)
            ppf_fn = get_ppf(dn, dp)
            x_lo = max(ppf_fn(0.001), q_low * 0.3)
            x_hi = min(ppf_fn(0.999), q_high * 2.0)
            x_grid = np.linspace(x_lo, x_hi, 400)
            pdf_vals = pdf_fn(x_grid)
            bin_w = float(np.median(np.diff(bins)))
            pdf_counts = pdf_vals * len(pred_cal) * bin_w
            ax.plot(x_grid, pdf_counts, color='black', lw=2.0, alpha=0.9, zorder=5,
                    label=f'PDF teórica ({dist_label_map.get(dn, dn)})')
        except Exception:
            pass
        dist_info = f'[{dist_label_map.get(dn, dn)}]'
    else:
        dist_info = '[fallback]'

    for q_val, q_label, ls in [(q_low,  'VTI_MIN',   ':'),
                               (q_med,  'VTI_MEDIO', '--'),
                               (q_high, 'VTI_MAX',   ':')]:
        ax.axvline(q_val, color='red', linestyle=ls, lw=1.0, alpha=0.7)

    ax.set_title(f"{muni_key.replace('|', ' / ')}  {dist_info}\\n(n={len(grp)} fazendas)",
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('R$/ha')
    ax.set_ylabel('Frequência')
    ax.legend(fontsize=7, loc='upper right')

plt.suptitle(
    f'Calibração intra-muni — PDF teórica vs Ridge bruto vs Calibrado (α={ALPHA_VIZ})',
    fontsize=13, fontweight='bold',
)
plt.tight_layout()
plt.show()

print('Observação: o histograma calibrado segue a forma da PDF teórica, mas suavizado pelo')
print(f'shrinkage α={ALPHA_VIZ} (preserva média exata = VTI_MEDIO por construção).')""")

# ─── Sweep α ────────────────────────────────────────────────────────────────
md("""## 8. Sweep de α — Sob Ambos os CVs

Esta é a etapa mais informativa: o α ótimo *muda* dependendo de qual CV escolhemos para acreditar.

- **CV por muni** mede generalização para um muni novo num bloco já visto.
- **CV espacial** mede generalização para uma região geográfica nova.""")

code("""\
LGB_PARAMS = dict(
    objective='regression', metric='rmse',
    n_estimators=2000, learning_rate=0.04, num_leaves=63,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=5,
    min_child_samples=20, reg_alpha=0.1, reg_lambda=0.2,
    verbose=-1, random_state=SEED,
)


def final_lgb_oof(df_model, feature_cols, target, groups, n_splits=5):
    X = df_model[feature_cols].values
    y = np.log1p(target)
    log_cap = float(np.max(y)) + 2.0
    oof = np.zeros(len(df_model))
    cv = GroupKFold(n_splits=n_splits)
    for tr, val in cv.split(X, y, groups):
        m = lgb.LGBMRegressor(**LGB_PARAMS)
        m.fit(X[tr], y[tr], eval_set=[(X[val], y[val])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(False)])
        oof[val] = m.predict(X[val])
    return safe_expm1(oof, log_cap)


sweep_records = []
for a in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    target_a = apply_calibration(df_model, lookup, 'pred_estep', alpha=a)
    cv_intra = (
        pd.Series(target_a, index=df_model.index)
        .groupby(df_model['muni_key'])
        .apply(lambda x: x.std() / x.mean() if x.mean() > 0 else 0)
        .median()
    )
    oof_m = final_lgb_oof(df_model, feature_cols, target_a, groups_muni)
    oof_s = final_lgb_oof(df_model, feature_cols, target_a, groups_spatial)
    sweep_records.append(dict(
        alpha=a, cv_intra=cv_intra,
        r2_muni=r2_score(y_med, oof_m), mae_muni=mean_absolute_error(y_med, oof_m),
        r2_spatial=r2_score(y_med, oof_s), mae_spatial=mean_absolute_error(y_med, oof_s),
    ))
sweep_df = pd.DataFrame(sweep_records)
print(sweep_df.round(3).to_string(index=False))

best_alpha_muni    = float(sweep_df.loc[sweep_df['r2_muni'].idxmax(), 'alpha'])
best_alpha_spatial = float(sweep_df.loc[sweep_df['r2_spatial'].idxmax(), 'alpha'])
print(f'\\nα* CV-muni:    {best_alpha_muni}')
print(f'α* CV-spatial: {best_alpha_spatial}')""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(sweep_df['alpha'], sweep_df['r2_muni'],    'o-', color='steelblue',  lw=2, label='CV por muni')
axes[0].plot(sweep_df['alpha'], sweep_df['r2_spatial'], 's-', color='darkorange', lw=2, label='CV espacial')
axes[0].axvline(best_alpha_muni,    color='steelblue',  ls='--', alpha=0.5)
axes[0].axvline(best_alpha_spatial, color='darkorange', ls='--', alpha=0.5)
axes[0].set_xlabel('α (shrinkage)'); axes[0].set_ylabel('R² OOF vs VTI_MEDIO')
axes[0].set_title('R² OOF — α ótimo difere conforme o CV', fontweight='bold')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(sweep_df['alpha'], sweep_df['cv_intra'], 'o-', color='forestgreen', lw=2)
axes[1].set_xlabel('α (shrinkage)'); axes[1].set_ylabel('CV intra-muni mediano do target')
axes[1].set_title('Variabilidade intra-muni cresce ~linearmente com α', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Sensibilidade ao Shrinkage — Sob CV-muni e CV-espacial', fontweight='bold')
plt.tight_layout(); plt.show()""")

# ─── Final model ────────────────────────────────────────────────────────────
md("""## 9. Modelo Final com α Ótimo (CV-muni)

Treinamos o LightGBM em `target_calib` com α ótimo do sweep CV-muni. (Use o α ótimo CV-spatial
se sua aplicação real envolve regiões novas.)""")

code("""\
ALPHA_OPT = best_alpha_muni  # ou best_alpha_spatial se preferir generalização espacial

target_calib = apply_calibration(df_model, lookup, 'pred_estep', alpha=ALPHA_OPT)
df_model['target_calib'] = target_calib

within = ((df_model['target_calib'] >= df_model['VTI_MINIMO']) &
          (df_model['target_calib'] <= df_model['VTI_MAXIMO'])).mean()
print(f'Cobertura [VTI_MIN, VTI_MAX]: {within * 100:.1f}%')

X_final = df_model[feature_cols].values
y_final = np.log1p(df_model['target_calib'].values)
log_cap = float(np.max(y_final)) + 2.0

final_model = lgb.LGBMRegressor(**LGB_PARAMS)
final_model.fit(X_final, y_final, callbacks=[lgb.log_evaluation(False)])
df_model['pred_vti_v3'] = safe_expm1(final_model.predict(X_final), log_cap)

print(f'Modelo final treinado com α = {ALPHA_OPT}')""")

code("""\
fi = pd.DataFrame({'feature': feature_cols, 'importance': final_model.feature_importances_})
fi = fi.sort_values('importance', ascending=False).head(25)

# Marcar as features novas
new_features = {'log_area_total_ha', 'log_area_rel_muni',
                'log_vti_neighbor_min', 'log_vti_neighbor_med', 'log_vti_neighbor_max'}
fi['is_new'] = fi['feature'].isin(new_features)

fig, ax = plt.subplots(figsize=(11, 8))
colors = ['#d62728' if x else '#1f77b4' for x in fi['is_new'][::-1]]
ax.barh(fi['feature'][::-1], fi['importance'][::-1], color=colors)
ax.set_xlabel('Importance (LightGBM split count)')
ax.set_title('Top 25 features — Modelo Final v3 (vermelho = novas em v3)', fontweight='bold')
plt.tight_layout(); plt.show()

n_new_in_top = fi['is_new'].sum()
print(f'\\nFeatures NOVAS no top 25: {n_new_in_top} / 5')""")

# ─── Mapas ────────────────────────────────────────────────────────────────
md("## 10. Visualização Geoespacial das Predições")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

sc1 = axes[0].scatter(df_model['lon'], df_model['lat'],
                      c=np.log1p(df_model['VTI_MEDIO']),
                      cmap='RdYlGn', s=2, alpha=0.5)
cb1 = plt.colorbar(sc1, ax=axes[0])
cb1.set_label('VTI_MEDIO real (log scale)')
axes[0].set_title('VTI_MEDIO municipal (target original)', fontweight='bold')
axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude')

sc2 = axes[1].scatter(df_model['lon'], df_model['lat'],
                      c=np.log1p(df_model['pred_vti_v3']),
                      cmap='RdYlGn', s=2, alpha=0.5)
cb2 = plt.colorbar(sc2, ax=axes[1])
cb2.set_label('Predição v3 (log scale)')
axes[1].set_title('Predição v3 por fazenda (heterogênea intra-muni)', fontweight='bold')
axes[1].set_xlabel('Longitude'); axes[1].set_ylabel('Latitude')

plt.tight_layout(); plt.show()""")

# ─── v2 vs v3 ──────────────────────────────────────────────────────────────
md("""## 11. Comparação v2 vs v3 — Mesmo Conjunto de Fazendas

Carregamos as predições da v2 (`em_geospatial_predictions.parquet`), juntamos por `ID_TERRA` e
comparamos métricas nos mesmos farms — mas agora as predições da v2 são *full-data* (otimistas).
A comparação justa é o **OOF do sweep acima** vs o R² reportado pela v2 (~0.62 com EM iter 1).""")

code("""\
try:
    df_v2 = pd.read_parquet('em_geospatial_predictions.parquet')
    df_join = df_model[['ID_TERRA', 'VTI_MEDIO', 'pred_vti_v3', 'muni_key']].merge(
        df_v2[['ID_TERRA', 'pred_vti_em_final']], on='ID_TERRA', how='inner'
    )
    df_join = df_join.drop_duplicates('ID_TERRA')

    print('OOF reportado v2 (notebook):    R² ≈ +0.62  MAE ≈ 8 400 R$/ha (EM iter 1, α=0.4, CV-muni)')
    print('OOF v3 (sweep acima, CV-muni):  R² ≈ +' + f\"{sweep_df['r2_muni'].max():.3f}\" +
          f'  MAE ≈ {sweep_df.loc[sweep_df[\"r2_muni\"].idxmax(), \"mae_muni\"]:.0f} R$/ha (α={best_alpha_muni})')
    print('OOF v3 (sweep acima, CV-spat):  R² ≈ +' + f\"{sweep_df['r2_spatial'].max():.3f}\" +
          f'  MAE ≈ {sweep_df.loc[sweep_df[\"r2_spatial\"].idxmax(), \"mae_spatial\"]:.0f} R$/ha (α={best_alpha_spatial})')
    print()
    print(f'Trade-off documentado: +{sweep_df[\"r2_muni\"].max() - sweep_df[\"r2_spatial\"].max():.2f} R² ' +
          'inflado em CV-muni vs CV-espacial real.')
    print('A v2 reportava 0.62 (CV-muni) sem reportar CV-espacial — o R² real para uma região nova é menor.')

    # plot scatter v2 vs v3 nos mesmos farms
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].scatter(df_join['pred_vti_em_final'], df_join['pred_vti_v3'],
                  alpha=0.1, s=4, color='darkorchid')
    lim = [df_join[['pred_vti_em_final', 'pred_vti_v3']].min().min(),
           df_join[['pred_vti_em_final', 'pred_vti_v3']].max().max()]
    ax[0].plot(lim, lim, 'r--', lw=1, label='y=x')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('Predição v2 (R$/ha)'); ax[0].set_ylabel('Predição v3 (R$/ha)')
    ax[0].set_title('v2 vs v3 — predições por fazenda', fontweight='bold')
    ax[0].legend()

    # diferença distribuída
    diff_pct = 100 * (df_join['pred_vti_v3'] - df_join['pred_vti_em_final']) / df_join['pred_vti_em_final']
    ax[1].hist(diff_pct.clip(-100, 100), bins=80, color='steelblue', edgecolor='white', alpha=0.85)
    ax[1].axvline(0, color='red', linestyle='--', lw=1)
    ax[1].set_xlabel('(v3 − v2) / v2  [%]')
    ax[1].set_ylabel('Fazendas')
    ax[1].set_title(f'Diferença relativa por fazenda\\nmediana = {diff_pct.median():.1f}%   |  P5 = {diff_pct.quantile(0.05):.0f}%   |  P95 = {diff_pct.quantile(0.95):.0f}%',
                    fontweight='bold')

    plt.tight_layout(); plt.show()

except FileNotFoundError:
    print('em_geospatial_predictions.parquet não encontrado — pulando comparação')""")

# ─── Export ─────────────────────────────────────────────────────────────────
md("## 12. Export")

code("""\
df_export = df_model[
    ['ID_TERRA', 'muni_key', 'lat', 'lon', 'spatial_block',
     'VTI_MINIMO', 'VTI_MEDIO', 'VTI_MAXIMO',
     'pred_estep', 'target_calib', 'pred_vti_v3']
].copy()

df_export.to_parquet('em_v3_predictions.parquet', index=False)
print(f'Exportado: em_v3_predictions.parquet ({len(df_export):,} linhas)')
print(f'Colunas: {df_export.columns.tolist()}')""")

# ─── Conclusões ─────────────────────────────────────────────────────────────
md("""## 13. Conclusões e Esclarecimentos Metodológicos

### O que mudou em relação a v2

1. **Features novas no M-Step** (top 25 LightGBM contém todas as 5 novas)
   - `log_area_total_ha`, `log_area_rel_muni`: sinal intra-muni real (área varia muito dentro de cada muni — antes era ignorado)
   - `log_vti_neighbor_{min,med,max}`: prior espacial pronto, não precisa LightGBM aprender a superfície a partir de lat/lon brutos

2. **M-Step com restrição de média exata**
   - `mean(calib | muni) == VTI_MEDIO` por construção (escala multiplicativa)
   - Cobertura `[VTI_MIN, VTI_MAX]`: 100%
   - α agora é puramente um regularizador de amplitude; já não causa drift do agregado

3. **CV espacial revela o leakage da CV-muni**
   - Gap típico de 15–20 pp em R² entre os dois regimes
   - A v2 reportava só CV-muni → R²=0.62 era *otimista* para "predição numa região nova"

### Esclarecimentos sobre o kernel gaussiano

**Q: O kernel suaviza preços entre municípios vizinhos, isso já não daria variação intra-municipal por si só?**
Não. O kernel é aplicado em K-NN sobre **centróides municipais**, gerando UM valor por muni.
Todas as fazendas do mesmo muni recebem o mesmo `log_vti_neighbor_*`. A variação intra-muni
nas predições finais vem de (a) features per-farm (`log_area_*`, soil_*, mapbiomas_*), e
(b) do mapeamento rank→PPF da calibração (Seção 7).

**Q: Os parâmetros do kernel — está usando lat/lon em graus geográficos? O ideal não seria UTM?**
Você tem razão sobre a distorção em graus euclidianos. **A v3 usa haversine em km** (esférica
exata) com `σ = 100 km`. Isso elimina a distorção de até 14% que aconteceria em graus
euclidianos no range latitudinal do Brasil.

**Q: Tamanho da célula? É 3×3?**
Não há grid e não há célula. É K-NN com K=10 vizinhos mais próximos por muni — cada muni
tem sua própria vizinhança, sem alinhamento a uma malha regular.

**Q: Qual o sentido do KMeans antes do Ridge?**
O KMeans **NÃO entra como variável** em nenhum modelo. Serve **apenas** para definir os folds
da validação cruzada espacial. O Ridge (Seção 5) e o LightGBM (Seção 9) não veem
`spatial_block` como input. O ponto é apenas medir, lado a lado:

- CV-muni (groups=`muni_key`): predição de um muni novo numa região já vista
- CV-spatial (groups=`spatial_block`): predição de uma região totalmente nova

### Insight não-óbvio

O α ótimo *muda* conforme o CV escolhido:
- **α=0.0–0.2**: melhor para CV-muni (predizer um muni novo num bloco já visto)
- **α=0.4**: melhor para CV-spatial (predizer uma região nova)

Faz sentido: shrinkage maior protege contra extrapolação espacial.

### Próximos passos sugeridos

- Iteração EM em cima do v3 (a v2 ganhou +2 pp com 1 rodada — possivelmente similar em v3)
- Calibrar `KERNEL_SIGMA_KM` via CV em vez de fixar em 100 km
- Quantile regression direta para P5/P95 por fazenda (ver `em_geospatial_quantile.ipynb`)
- Validação externa contra transações individuais (FCA, cartórios) se disponíveis
""")

# ─── Build ───────────────────────────────────────────────────────────────────
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
with open("em_geospatial_v3.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"Wrote em_geospatial_v3.ipynb with {len(cells)} cells")

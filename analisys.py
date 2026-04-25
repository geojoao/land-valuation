# %%

from __future__ import annotations
import pandas as pd
import geopandas as gpd
from pathlib import Path
import os
from geobr import read_municipality

# %%
data_path = (
    Path(os.getcwd()) / "lost+found" / "municipios.csv"
)
sigef_path = Path(os.getcwd()) / "lost+found" / "SIGEF.gpkg"
snci_path = Path(os.getcwd()) / "lost+found" / "SNCI.gpkg"

irrigation_path = Path(os.getcwd()) / "lost+found" / 'irrigation_2022.tif'
second_crop_path = Path(os.getcwd()) / "lost+found" / 'second_crop_2022.tif'
mapbiomas_path = Path(os.getcwd()) / "lost+found" / 'mapbiomas_brasil_2022.tif'
soil_texture_path = (
    Path(os.getcwd()) / "lost+found" / 'soil_texture_000_030cm.tif'
)

# %%
resters = {
    "mapbiomas": mapbiomas_path,
    "irrigation": irrigation_path,
    "second_crop": second_crop_path,
    "soil_texture": soil_texture_path,
}

for raster in resters:
    if not resters[raster].exists():
        print(f"Raster {raster} not found. Please check the path.")

# %%
# munis_df = pd.read_csv(data_path)
# # print(munis_df.columns)
# # 'CODIGO_MUNICIPIO', 'NOME_MUNICIPIO', 'SIGLA_UF'
# munis_df.head(1)

# %%
# sigef_df = gpd.read_file(sigef_path)
# # print(sigef_df.columns)
# # 'codigo_parcela_sigef', 'responsavel_tecnico',
# #    'anotacao_responsavel_tecnico', 'situacao_imovel', 'codigo_imovel',
# #    'data_submissao', 'data_aprovacao', 'status', 'nome_area', 'matricula',
# #    'data_registro', 'codigo_municipio', 'codigo_uf', 'id_hexagono',
# #    'geometry'
# TARGET_COLS = ["codigo_parcela_sigef", "codigo_municipio", "geometry"]
# sigef_df = sigef_df[TARGET_COLS]
# sigef_df = sigef_df.rename(
#     columns={
#         "codigo_parcela_sigef": "ID_TERRA",
#         "codigo_municipio": "CODIGO_MUNICIPIO",
#     }
# )
# sigef_df.head(1)

# %%
# munis_geom = read_municipality()

# %%
# valid_codes = munis_df["CODIGO_MUNICIPIO"].unique()
# munis_geom = munis_geom[munis_geom["code_muni"].isin(valid_codes)].copy()

# # -------------------------------------------------------------------
# # 1. Ler e preparar SNCI
# # -------------------------------------------------------------------
# snci_df = gpd.read_file(snci_path)

# snci_df = snci_df[["numero_certificado_snci", "geometry"]].rename(
#     columns={"numero_certificado_snci": "ID_TERRA"}
# )

# # Garantir CRS igual
# snci_df = snci_df.to_crs(munis_geom.crs)

# # -------------------------------------------------------------------
# # 2. Criar centróides (mantém o índice!)
# # -------------------------------------------------------------------
# snci_centroids = snci_df.copy()
# snci_centroids["geometry"] = snci_centroids.geometry.centroid

# # -------------------------------------------------------------------
# # 3. Spatial join (point in polygon)
# # -------------------------------------------------------------------
# joined = gpd.sjoin(
#     snci_centroids,
#     munis_geom[["code_muni", "geometry"]],
#     how="left",
#     predicate="within",
# )

# # -------------------------------------------------------------------
# # 4. Resolver possíveis duplicações
# #    (1 código por ID_TERRA / índice)
# # -------------------------------------------------------------------
# codigo_muni = (
#     joined.reset_index()  # traz o índice original
#     .groupby("index")["code_muni"]
#     .first()  # pega o primeiro match
# )

# # -------------------------------------------------------------------
# # 5. Atribuir ao dataframe original (alinhado por índice)
# # -------------------------------------------------------------------
# snci_df["CODIGO_MUNICIPIO"] = codigo_muni
# snci_df.dropna(subset=["CODIGO_MUNICIPIO"], inplace=True)
# snci_df["CODIGO_MUNICIPIO"] = snci_df["CODIGO_MUNICIPIO"].astype(int)
# snci_df.reset_index(inplace=True)
# # -------------------------------------------------------------------
# # 6. Resultado
# # -------------------------------------------------------------------
# snci_df.head(1)

# %%
# terra_df = gpd.GeoDataFrame(
#     pd.concat([sigef_df, snci_df], ignore_index=True), crs=sigef_df.crs
# )
# terra_df.dropna(subset=["CODIGO_MUNICIPIO"], inplace=True)
# terra_df["CODIGO_MUNICIPIO"] = terra_df["CODIGO_MUNICIPIO"].astype(int)
# valid_codes = munis_df["CODIGO_MUNICIPIO"].unique()
# terra_df = terra_df[terra_df["CODIGO_MUNICIPIO"].isin(valid_codes)].copy()

# terra_df.to_file(Path(os.getcwd()) / "lost+found" / "terra_df.gpkg", driver="GPKG")

# %%
terra_df = gpd.read_file(Path(os.getcwd()) / "lost+found" / "terra_df.gpkg")
terra_df.drop(columns=["index"], inplace=True)

# %%
# terra_df.plot()

# %%
CRS_GEOG = 4326
CRS_AREA = 5880

terra_df = terra_df.to_crs(CRS_GEOG)
terra_df["area_ha"] = terra_df.to_crs(CRS_AREA).area.values / 10_000

area_geom_ha = terra_df["area_ha"]

# %%
# from shapely.geometry import box
# from shapely.prepared import prep
# from collections import defaultdict
# import rasterio
# import numpy as np
# from rasterio.features import geometry_window
# from shapely.geometry import box
# from tqdm import tqdm


# def zonal_weighted_proportions(geom_proj, src):
#     if not geom_proj.intersects(box(*src.bounds)):
#         return {}

#     try:
#         window = geometry_window(src, [geom_proj], pad_x=1, pad_y=1)
#     except Exception:
#         return {}

#     data = src.read(1, window=window, masked=True)
#     if data.size == 0:
#         return {}

#     transform = src.window_transform(window)
#     geom_prep = prep(geom_proj)

#     h, w = data.shape
#     weights = defaultdict(float)
#     total_weight = 0.0

#     for row in range(h):
#         for col in range(w):
#             cls = data[row, col]
#             if cls is np.ma.masked or cls <= 0:
#                 continue

#             # polígono real do pixel
#             x0, y0 = transform * (col, row)
#             x1, y1 = transform * (col + 1, row + 1)
#             pixel = box(x0, y1, x1, y0)

#             if not geom_prep.intersects(pixel):
#                 continue

#             inter = geom_proj.intersection(pixel)
#             if inter.is_empty:
#                 continue

#             frac = inter.area / pixel.area
#             if frac <= 0:
#                 continue

#             weights[int(cls)] += frac
#             total_weight += frac

#     if total_weight == 0:
#         return {}

#     return {cls: w / total_weight for cls, w in weights.items()}


# area_geom_ha = terra_df["area_ha"]

# results = []

# for raster_name in resters:
#     with rasterio.open(resters[raster_name]) as src:
#         terra_proj = terra_df.to_crs(src.crs)

#         for i, row in tqdm(terra_proj.iterrows(), total=len(terra_proj)):
#             geom = row.geometry
#             area_total_ha = area_geom_ha[i]

#             proportions = zonal_weighted_proportions(geom, src)

#             rec = {
#                 "ID_TERRA": row.ID_TERRA,
#                 "raster": raster_name,
#                 "area_total_ha": area_total_ha,
#             }

#             for cls, prop in proportions.items():
#                 rec[f"{raster_name}_{cls}_pct"] = prop
#                 rec[f"{raster_name}_{cls}_ha"] = prop * area_total_ha

#             results.append(rec)

# %%
# # ============================================================
# # ZONAL WEIGHTED PROPORTIONS
# # Batch + Parallel Processing (CPU bound)
# # ============================================================

# from shapely.geometry import box
# from shapely.prepared import prep
# from collections import defaultdict
# import numpy as np
# import rasterio
# from rasterio.features import geometry_window
# from concurrent.futures import ProcessPoolExecutor, as_completed
# from tqdm import tqdm
# import numpy as np


# # ------------------------------------------------------------
# # Core zonal calculation
# # ------------------------------------------------------------
# def zonal_weighted_proportions(geom_proj, src):
#     if not geom_proj.intersects(box(*src.bounds)):
#         return {}

#     try:
#         window = geometry_window(src, [geom_proj], pad_x=1, pad_y=1)
#     except Exception:
#         return {}

#     data = src.read(1, window=window, masked=True)
#     if data.size == 0:
#         return {}

#     transform = src.window_transform(window)
#     geom_prep = prep(geom_proj)

#     h, w = data.shape
#     weights = defaultdict(float)
#     total_weight = 0.0

#     for row in range(h):
#         for col in range(w):
#             cls = data[row, col]
#             if cls is np.ma.masked or cls <= 0:
#                 continue

#             x0, y0 = transform * (col, row)
#             x1, y1 = transform * (col + 1, row + 1)
#             pixel = box(x0, y1, x1, y0)

#             if not geom_prep.intersects(pixel):
#                 continue

#             inter = geom_proj.intersection(pixel)
#             if inter.is_empty:
#                 continue

#             frac = inter.area / pixel.area
#             if frac <= 0:
#                 continue

#             weights[int(cls)] += frac
#             total_weight += frac

#     if total_weight == 0:
#         return {}

#     return {cls: w / total_weight for cls, w in weights.items()}


# # ------------------------------------------------------------
# # Worker function (runs in each process)
# # ------------------------------------------------------------
# def process_batch(args):
#     raster_name, raster_path, terra_batch, area_geom_ha = args
#     results = []

#     with rasterio.open(raster_path) as src:
#         terra_proj = terra_batch.to_crs(src.crs)

#         for idx, row in terra_proj.iterrows():
#             geom = row.geometry
#             area_total_ha = area_geom_ha.loc[idx]

#             proportions = zonal_weighted_proportions(geom, src)

#             rec = {
#                 "ID_TERRA": row.ID_TERRA,
#                 "raster": raster_name,
#                 "area_total_ha": area_total_ha,
#             }

#             for cls, prop in proportions.items():
#                 rec[f"{raster_name}_{cls}_pct"] = prop
#                 rec[f"{raster_name}_{cls}_ha"] = prop * area_total_ha

#             results.append(rec)

#     return results


# # ------------------------------------------------------------
# # Parallel runner
# # ------------------------------------------------------------
# def run_parallel(
#     terra_df, area_geom_ha, resters, batch_size=200, max_workers=None
# ):
#     all_results = []

#     indices = terra_df.index.to_numpy()
#     batches = np.array_split(indices, max(1, len(indices) // batch_size))

#     tasks = []
#     for raster_name, raster_path in resters.items():
#         for batch_idx in batches:
#             terra_batch = terra_df.loc[batch_idx]
#             tasks.append((raster_name, raster_path, terra_batch, area_geom_ha))

#     with ProcessPoolExecutor(max_workers=max_workers) as executor:
#         futures = [executor.submit(process_batch, task) for task in tasks]

#         for future in tqdm(
#             as_completed(futures),
#             total=len(futures),
#             desc="Processando batches",
#         ):
#             all_results.extend(future.result())

#     return all_results


# # ------------------------------------------------------------
# # Example execution
# # ------------------------------------------------------------
# # terra_df        -> GeoDataFrame com coluna geometry e ID_TERRA
# # area_geom_ha    -> Series indexada pelo mesmo índice do terra_df
# # resters         -> dict {nome_raster: caminho_raster}

# results = run_parallel(
#     terra_df=terra_df,
#     area_geom_ha=area_geom_ha,
#     resters=resters,
#     batch_size=1000,  # ajuste conforme memória
#     max_workers=4,  # normalmente = número de CPUs
# )

# # results -> lista de dicionários pronta para virar DataFrame

# %%
# ============================================================
# ZONAL WEIGHTED PROPORTIONS
# Parallel Processing + Partial Checkpoint + Resume
# ============================================================


import json
import os
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_window
from shapely.geometry import box
from shapely.prepared import prep
from tqdm import tqdm


# ------------------------------------------------------------
# Core zonal calculation
# ------------------------------------------------------------
def zonal_weighted_proportions(geom_proj, src):
    """
    Calcula a proporção ponderada por área de interseção entre a geometria
    e os pixels válidos do raster.
    """
    if geom_proj is None or geom_proj.is_empty:
        return {}

    raster_bounds_geom = box(*src.bounds)
    if not geom_proj.intersects(raster_bounds_geom):
        return {}

    try:
        window = geometry_window(src, [geom_proj], pad_x=1, pad_y=1)
    except Exception:
        return {}

    data = src.read(1, window=window, masked=True)
    if data.size == 0:
        return {}

    transform = src.window_transform(window)
    geom_prep = prep(geom_proj)

    h, w = data.shape
    weights = defaultdict(float)
    total_weight = 0.0

    pixel_area = abs(transform.a * transform.e)

    for row in range(h):
        for col in range(w):
            cls = data[row, col]

            if np.ma.is_masked(cls):
                continue

            cls = float(cls)
            if cls <= 0:
                continue

            x0, y0 = transform * (col, row)
            x1, y1 = transform * (col + 1, row + 1)

            pixel = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

            if not geom_prep.intersects(pixel):
                continue

            inter = geom_proj.intersection(pixel)
            if inter.is_empty:
                continue

            inter_area = inter.area
            if inter_area <= 0:
                continue

            frac = inter_area / pixel_area
            if frac <= 0:
                continue

            weights[int(cls)] += frac
            total_weight += frac

    if total_weight == 0:
        return {}

    return {cls: weight / total_weight for cls, weight in weights.items()}


# ------------------------------------------------------------
# Worker function
# ------------------------------------------------------------
def process_batch(task):
    """
    Processa um batch de geometrias para um raster específico.
    Retorna metadados da tarefa e os resultados.
    """
    task_id = task["task_id"]
    raster_name = task["raster_name"]
    raster_path = task["raster_path"]
    terra_batch = task["terra_batch"]
    area_batch = task["area_batch"]

    results = []

    try:
        with rasterio.open(raster_path) as src:
            terra_proj = terra_batch.to_crs(src.crs)

            for idx, row in terra_proj.iterrows():
                geom = row.geometry
                area_total_ha = area_batch.loc[idx]

                proportions = zonal_weighted_proportions(geom, src)

                rec = {
                    "ID_TERRA": row["ID_TERRA"],
                    "row_index": idx,
                    "raster": raster_name,
                    "area_total_ha": area_total_ha,
                }

                for cls, prop in proportions.items():
                    rec[f"{raster_name}_{cls}_pct"] = prop
                    rec[f"{raster_name}_{cls}_ha"] = prop * area_total_ha

                results.append(rec)

        return {
            "task_id": task_id,
            "raster_name": raster_name,
            "status": "success",
            "results": results,
            "error": None,
        }

    except Exception as e:
        return {
            "task_id": task_id,
            "raster_name": raster_name,
            "status": "error",
            "results": [],
            "error": str(e),
        }


# ------------------------------------------------------------
# Checkpoint helpers
# ------------------------------------------------------------
def _load_checkpoint(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    progress_file = checkpoint_dir / "progress.json"
    partial_file = checkpoint_dir / "partial_results.parquet"
    errors_file = checkpoint_dir / "errors.json"

    done_tasks = set()
    errors = []

    if progress_file.exists():
        with open(progress_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            done_tasks = set(data.get("done_tasks", []))

    if errors_file.exists():
        with open(errors_file, "r", encoding="utf-8") as f:
            errors = json.load(f)

    return {
        "checkpoint_dir": checkpoint_dir,
        "progress_file": progress_file,
        "partial_file": partial_file,
        "errors_file": errors_file,
        "done_tasks": done_tasks,
        "errors": errors,
    }


def _save_progress(progress_file, done_tasks):
    tmp_file = progress_file.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(
            {"done_tasks": sorted(done_tasks)}, f, ensure_ascii=False, indent=2
        )
    os.replace(tmp_file, progress_file)


def _save_errors(errors_file, errors):
    tmp_file = errors_file.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    os.replace(tmp_file, errors_file)


def _append_partial_results(partial_file, batch_results):
    """
    Salva incrementalmente os resultados parciais.
    Estratégia simples e robusta:
    - se já existe parquet, carrega, concatena e sobrescreve.
    - para volumes muito grandes, podemos migrar para particionamento por arquivos.
    """
    if not batch_results:
        return

    new_df = pd.DataFrame(batch_results)

    if partial_file.exists():
        old_df = pd.read_parquet(partial_file)
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df

    tmp_file = partial_file.with_suffix(".tmp.parquet")
    out_df.to_parquet(tmp_file, index=False)
    os.replace(tmp_file, partial_file)


# ------------------------------------------------------------
# Task builder
# ------------------------------------------------------------
def build_tasks(terra_df, area_geom_ha, rasters, batch_size):
    indices = terra_df.index.to_numpy()
    n_batches = max(1, int(np.ceil(len(indices) / batch_size)))
    batches = np.array_split(indices, n_batches)

    tasks = []
    task_counter = 0

    for raster_name, raster_path in rasters.items():
        for batch_num, batch_idx in enumerate(batches):
            if len(batch_idx) == 0:
                continue

            terra_batch = terra_df.loc[batch_idx].copy()
            area_batch = area_geom_ha.loc[batch_idx].copy()

            task_id = f"{raster_name}__batch_{batch_num:06d}"

            tasks.append(
                {
                    "task_id": task_id,
                    "raster_name": raster_name,
                    "raster_path": raster_path,
                    "terra_batch": terra_batch,
                    "area_batch": area_batch,
                }
            )
            task_counter += 1

    return tasks


# ------------------------------------------------------------
# Parallel runner with resume
# ------------------------------------------------------------
def run_parallel(
    terra_df,
    area_geom_ha,
    rasters,
    batch_size=200,
    max_workers=None,
    checkpoint_dir="checkpoint_zonal",
):
    """
    Executa o processamento em paralelo com:
    - checkpoint incremental
    - retomada automática
    - persistência de erros
    """
    ckpt = _load_checkpoint(checkpoint_dir)

    all_tasks = build_tasks(
        terra_df=terra_df,
        area_geom_ha=area_geom_ha,
        rasters=rasters,
        batch_size=batch_size,
    )

    pending_tasks = [
        t for t in all_tasks if t["task_id"] not in ckpt["done_tasks"]
    ]

    print(f"Total de tarefas: {len(all_tasks)}")
    print(f"Tarefas já concluídas: {len(ckpt['done_tasks'])}")
    print(f"Tarefas pendentes: {len(pending_tasks)}")

    if not pending_tasks:
        print("Nada a processar. Carregando resultado parcial existente.")
        if ckpt["partial_file"].exists():
            return pd.read_parquet(ckpt["partial_file"]).to_dict(
                orient="records"
            )
        return []

    done_tasks = set(ckpt["done_tasks"])
    errors = list(ckpt["errors"])

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_batch, task): task
            for task in pending_tasks
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Processando batches",
        ):
            task = futures[future]

            try:
                result = future.result()
            except Exception as e:
                errors.append(
                    {
                        "task_id": task["task_id"],
                        "raster_name": task["raster_name"],
                        "error": f"Falha no future/result: {str(e)}",
                    }
                )
                _save_errors(ckpt["errors_file"], errors)
                continue

            if result["status"] == "success":
                _append_partial_results(
                    ckpt["partial_file"], result["results"]
                )
                done_tasks.add(result["task_id"])
                _save_progress(ckpt["progress_file"], done_tasks)
            else:
                errors.append(
                    {
                        "task_id": result["task_id"],
                        "raster_name": result["raster_name"],
                        "error": result["error"],
                    }
                )
                _save_errors(ckpt["errors_file"], errors)

    if ckpt["partial_file"].exists():
        final_df = pd.read_parquet(ckpt["partial_file"])
        return final_df.to_dict(orient="records")

    return []


# ------------------------------------------------------------
# Optional final consolidation
# ------------------------------------------------------------
def load_partial_results(checkpoint_dir="checkpoint_zonal"):
    partial_file = Path(checkpoint_dir) / "partial_results.parquet"
    if partial_file.exists():
        return pd.read_parquet(partial_file)
    return pd.DataFrame()


# ------------------------------------------------------------
# Example execution
# ------------------------------------------------------------
# terra_df     -> GeoDataFrame com coluna geometry e ID_TERRA
# area_geom_ha -> Series indexada pelo mesmo índice do terra_df
# rasters      -> dict {nome_raster: caminho_raster}

results = run_parallel(
    terra_df=terra_df,
    area_geom_ha=area_geom_ha,
    rasters=resters,
    batch_size=200,
    max_workers=4,
    checkpoint_dir="checkpoint_zonal",
)

# results -> lista de dicionários pronta para virar DataFrame

# Se quiser carregar manualmente depois:
# df_results = load_partial_results("checkpoint_zonal")



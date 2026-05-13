"""
Scraper para o site Chaozao (imóveis rurais).

Combina dois endpoints:
  1. /properties/all-map-properties  -> lista leve (id, code, coords) de TODOS os imóveis
  2. /properties/combined-search     -> detalhes ricos, paginado

Faz merge pelo id e exporta como GeoPackage (.gpkg).

Uso:
    python scrape_chaozao.py --type comprar --out fazendas.gpkg
    python scrape_chaozao.py --type comprar --state "São Paulo" --out sp.gpkg
    python scrape_chaozao.py --type comprar --max-pages 5 --out teste.gpkg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import requests
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
from tqdm import tqdm

BASE_URL = "https://dev.chaozao.com.br"
MAP_ENDPOINT = f"{BASE_URL}/properties/all-map-properties"
SEARCH_ENDPOINT = f"{BASE_URL}/properties/combined-search"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    "Referer": "https://chaozao.com.br/",
    "Origin": "https://chaozao.com.br",
}


# ---------------------------------------------------------------------------
# Coordinate parsing
# ---------------------------------------------------------------------------

# Aceita formatos como:
#   "23° 5' 57.13\" S"
#   "16°11'39\"S"
#   "20° 56' 9.98\" S"
DMS_RE = re.compile(
    r"""
    \s*(\d+(?:\.\d+)?)\s*[°º]      # graus
    \s*(\d+(?:\.\d+)?)?\s*['′]?    # minutos (opcional)
    \s*(\d+(?:\.\d+)?)?\s*["″]?    # segundos (opcional)
    \s*([NSEWOL])?                 # hemisfério (N/S/E/W; O=Oeste, L=Leste em PT)
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)


def dms_to_decimal(value: str | float | int | None) -> float | None:
    """Converte DMS ('23° 5\' 57.13" S') para decimal. Aceita decimal direto também."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    # Pode já vir em decimal (ex: "-23.099")
    try:
        return float(s)
    except ValueError:
        pass

    m = DMS_RE.match(s)
    if not m:
        return None

    deg = float(m.group(1))
    minutes = float(m.group(2) or 0)
    seconds = float(m.group(3) or 0)
    hemi = (m.group(4) or "").upper()

    decimal = deg + minutes / 60.0 + seconds / 3600.0
    if hemi in ("S", "W", "O"):  # O = Oeste em português
        decimal = -decimal
    return decimal


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    return s


def get_json(session: requests.Session, url: str, params: dict | None = None,
             max_retries: int = 4, backoff: float = 1.5) -> Any:
    """GET com retry exponencial simples."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 429:
                wait = backoff ** (attempt + 1)
                print(f"  429 rate-limited, esperando {wait:.1f}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, json.JSONDecodeError) as exc:
            last_exc = exc
            wait = backoff ** (attempt + 1)
            print(f"  Tentativa {attempt + 1} falhou ({exc}); retry em {wait:.1f}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Falha após {max_retries} tentativas: {last_exc}")


# ---------------------------------------------------------------------------
# Endpoint 1: lista leve do mapa
# ---------------------------------------------------------------------------

def fetch_map_properties(session: requests.Session, filters: dict) -> list[dict]:
    """Retorna a lista completa do endpoint /all-map-properties."""
    params = {
        "type": filters.get("type", "comprar"),
        "city": filters.get("city", ""),
        "state": filters.get("state", ""),
        "areaType": filters.get("areaType", ""),
        "minPrice": filters.get("minPrice", ""),
        "maxPrice": filters.get("maxPrice", ""),
        "minSize": filters.get("minSize", ""),
        "maxSize": filters.get("maxSize", ""),
        "Attributes": filters.get("Attributes", ""),
        "title": filters.get("title", ""),
        "sortBy": filters.get("sortBy", "new"),
    }
    print(f"[1/2] Baixando lista do mapa em {MAP_ENDPOINT}...")
    data = get_json(session, MAP_ENDPOINT, params=params)
    if not isinstance(data, list):
        # alguns backends embrulham em {"data": [...]}
        data = data.get("data") or data.get("properties") or []
    print(f"      -> {len(data)} imóveis no mapa")
    return data


# ---------------------------------------------------------------------------
# Endpoint 2: detalhes paginados
# ---------------------------------------------------------------------------

def fetch_combined_search(session: requests.Session, filters: dict,
                          page_size: int = 50, max_pages: int | None = None,
                          delay: float = 0.3) -> list[dict]:
    """Itera por todas as páginas de /combined-search."""
    base_params = {
        "pageSize": page_size,
        "type": filters.get("type", "comprar"),
        "city": filters.get("city", ""),
        "state": filters.get("state", ""),
        "areaType": filters.get("areaType", ""),
        "minPrice": filters.get("minPrice", ""),
        "maxPrice": filters.get("maxPrice", ""),
        "minSize": filters.get("minSize", ""),
        "maxSize": filters.get("maxSize", ""),
        "Attributes": filters.get("Attributes", ""),
        "title": filters.get("title", ""),
        "sortBy": filters.get("sortBy", "new"),
    }

    all_items: list[dict] = []
    page = 1
    total_pages: int | None = None

    print(f"[2/2] Baixando detalhes de {SEARCH_ENDPOINT}...")
    pbar = tqdm(desc="      páginas", unit="pg")
    while True:
        params = {**base_params, "page": page}
        data = get_json(session, SEARCH_ENDPOINT, params=params)

        # A resposta pode vir como {properties: [...], totalPages: N, ...}
        # ou como lista direta. Tentamos identificar.
        if isinstance(data, dict):
            items = (data.get("properties")
                     or data.get("data")
                     or data.get("results")
                     or [])
            if total_pages is None:
                total_pages = (data.get("totalPages")
                               or data.get("pageCount")
                               or data.get("pages"))
                if total_pages:
                    pbar.total = total_pages
                    pbar.refresh()
        else:
            items = data

        if not items:
            break

        all_items.extend(items)
        pbar.update(1)
        pbar.set_postfix(coletados=len(all_items))

        # Critério de parada
        if max_pages is not None and page >= max_pages:
            break
        if total_pages is not None and page >= total_pages:
            break
        if len(items) < page_size:
            # última página parcial
            break

        page += 1
        time.sleep(delay)

    pbar.close()
    print(f"      -> {len(all_items)} registros detalhados")
    return all_items


# ---------------------------------------------------------------------------
# Normalização e merge
# ---------------------------------------------------------------------------

def _join_titles(items: Iterable[dict] | None, key: str = "title") -> str:
    if not items:
        return ""
    return "; ".join(
        str(x.get(key, "")).strip()
        for x in items
        if isinstance(x, dict) and x.get(key)
    )


def _strip_html(html: str | None) -> str:
    if not html:
        return ""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def flatten_property(p: dict) -> dict:
    """Achata um registro de imóvel para um dicionário plano (compatível com .gpkg)."""
    principal = p.get("principalAttribute") or {}
    owner = p.get("owner") or {}

    # primeira foto disponível
    media = p.get("media") or []
    first_pic = next((m.get("url") for m in media
                      if isinstance(m, dict) and m.get("mediaType") == "PICTURE"), "")
    first_video = next((m.get("url") for m in media
                        if isinstance(m, dict) and m.get("mediaType") == "VIDEO"), "")

    slug = p.get("slug") or ""
    public_url = f"https://chaozao.com.br/imovel/{slug}" if slug else ""

    return {
        "id": p.get("id"),
        "code": p.get("code"),
        "title": p.get("title"),
        "description": _strip_html(p.get("description")),
        "price": p.get("price"),
        "price_per_area": p.get("pricePerArea"),
        "area": p.get("area"),
        "area_type": p.get("areaType"),
        "converted_area_m2": p.get("convertedArea"),
        "open_area": p.get("openArea"),
        "reserved_area": p.get("reservedArea"),
        "status": p.get("status"),
        "finality": p.get("propertyFinality"),
        "priority": p.get("priority"),
        "note": p.get("propertyNote"),
        "auction": p.get("auction"),
        "low30": p.get("low30"),
        "city": p.get("city"),
        "state": p.get("state"),
        "zone": p.get("zone"),
        "address": p.get("address"),
        "lat_raw": p.get("lat"),
        "long_raw": p.get("long"),
        "principal_attribute": principal.get("title"),
        "attributes": _join_titles(p.get("attributes")),
        "sub_attributes": _join_titles(p.get("subAttributes")),
        "features": _join_titles(p.get("features")),
        "owner_name": owner.get("name"),
        "owner_role": owner.get("role"),
        "owner_phone": owner.get("telNumber"),
        "owner_email": owner.get("email"),
        "views": p.get("counterViews"),
        "clicks": p.get("counterClicks"),
        "created_at": p.get("created_at"),
        "updated_at": p.get("updatedAt"),
        "approval_date": p.get("approvalDate"),
        "rainfall_index": p.get("rainfallIndex"),
        "first_picture": first_pic,
        "first_video": first_video,
        "media_count": len(media),
        "slug": slug,
        "url": public_url,
    }


def merge_records(map_items: list[dict], detail_items: list[dict]) -> pd.DataFrame:
    """Mescla a lista do mapa com os detalhes pelo id, e converte coords."""
    # detalhes -> dataframe achatado
    detail_rows = [flatten_property(p) for p in detail_items]
    df_detail = pd.DataFrame(detail_rows)

    # mapa -> dataframe simples (id, code, lat, lng) sempre presente
    map_rows = []
    for m in map_items:
        coords = m.get("coords") or {}
        map_rows.append({
            "id": m.get("id"),
            "code": m.get("code"),
            "map_lat_raw": coords.get("lat"),
            "map_lng_raw": coords.get("lng"),
        })
    df_map = pd.DataFrame(map_rows)

    # merge OUTER pelo id: assim mantemos imóveis que apareceram em só um dos endpoints
    if not df_detail.empty and not df_map.empty:
        df = df_map.merge(df_detail, on="id", how="outer", suffixes=("", "_detail"))
        # consolida 'code': preferimos do detalhe se existir
        if "code_detail" in df.columns:
            df["code"] = df["code_detail"].combine_first(df["code"])
            df = df.drop(columns=["code_detail"])
    elif not df_detail.empty:
        df = df_detail.copy()
        df["map_lat_raw"] = None
        df["map_lng_raw"] = None
    else:
        df = df_map.copy()

    # Coordenada final: prefere a do endpoint de mapa (mais confiável p/ a busca);
    # cai pro 'lat_raw'/'long_raw' do detalhe se faltar.
    def pick(row, primary, fallback):
        return row[primary] if pd.notna(row.get(primary)) and str(row.get(primary)).strip() else row.get(fallback)

    if "lat_raw" not in df.columns:
        df["lat_raw"] = None
    if "long_raw" not in df.columns:
        df["long_raw"] = None

    df["lat_source"] = df.apply(lambda r: pick(r, "map_lat_raw", "lat_raw"), axis=1)
    df["lng_source"] = df.apply(lambda r: pick(r, "map_lng_raw", "long_raw"), axis=1)

    df["latitude"] = df["lat_source"].apply(dms_to_decimal)
    df["longitude"] = df["lng_source"].apply(dms_to_decimal)

    return df


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def to_geopackage(df: pd.DataFrame, out_path: Path, layer: str = "properties") -> None:
    """Salva como GeoPackage. Linhas sem coords vão para uma layer 'properties_no_geom'."""
    has_geom = df["latitude"].notna() & df["longitude"].notna()
    df_geo = df[has_geom].copy()
    df_nogeo = df[~has_geom].copy()

    if not df_geo.empty:
        geometry = [Point(xy) for xy in zip(df_geo["longitude"], df_geo["latitude"])]
        gdf = gpd.GeoDataFrame(df_geo, geometry=geometry, crs="EPSG:4326")

        # GeoPackage não aceita colunas object com tipos mistos esquisitos; tudo p/ str se necessário
        for col in gdf.columns:
            if col == "geometry":
                continue
            if gdf[col].dtype == object:
                gdf[col] = gdf[col].where(gdf[col].notna(), None)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Sobrescreve o arquivo limpo
        if out_path.exists():
            out_path.unlink()
        gdf.to_file(out_path, layer=layer, driver="GPKG")
        print(f"\n✓ {len(gdf)} imóveis com geometria -> {out_path} (layer '{layer}')")
    else:
        print("\n⚠ Nenhum imóvel com coordenadas válidas.")

    if not df_nogeo.empty:
        # Salva os sem-geometria como uma segunda layer só de atributos (também via GPKG)
        # GPKG suporta layers atributo-only via fiona, mas é mais simples salvar um CSV ao lado.
        csv_path = out_path.with_suffix(".no_geom.csv")
        df_nogeo.to_csv(csv_path, index=False)
        print(f"  + {len(df_nogeo)} sem coordenadas -> {csv_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Scraper Chaozao -> GeoPackage")
    ap.add_argument("--type", default="comprar", help="comprar | alugar | arrendar")
    ap.add_argument("--city", default="")
    ap.add_argument("--state", default="")
    ap.add_argument("--area-type", dest="areaType", default="")
    ap.add_argument("--min-price", dest="minPrice", default="")
    ap.add_argument("--max-price", dest="maxPrice", default="")
    ap.add_argument("--min-size", dest="minSize", default="")
    ap.add_argument("--max-size", dest="maxSize", default="")
    ap.add_argument("--attributes", dest="Attributes", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--sort-by", dest="sortBy", default="new")
    ap.add_argument("--page-size", type=int, default=50)
    ap.add_argument("--max-pages", type=int, default=None,
                    help="limite de páginas (útil para testes)")
    ap.add_argument("--delay", type=float, default=0.3,
                    help="segundos entre páginas")
    ap.add_argument("--out", type=Path, default=Path("chaozao.gpkg"))
    ap.add_argument("--save-raw", type=Path, default=None,
                    help="opcional: salva os JSONs brutos neste diretório")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    filters = {
        "type": args.type,
        "city": args.city,
        "state": args.state,
        "areaType": args.areaType,
        "minPrice": args.minPrice,
        "maxPrice": args.maxPrice,
        "minSize": args.minSize,
        "maxSize": args.maxSize,
        "Attributes": args.Attributes,
        "title": args.title,
        "sortBy": args.sortBy,
    }

    session = make_session()

    map_items = fetch_map_properties(session, filters)
    detail_items = fetch_combined_search(
        session, filters,
        page_size=args.page_size,
        max_pages=args.max_pages,
        delay=args.delay,
    )

    if args.save_raw:
        args.save_raw.mkdir(parents=True, exist_ok=True)
        (args.save_raw / "map_properties.json").write_text(
            json.dumps(map_items, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.save_raw / "combined_search.json").write_text(
            json.dumps(detail_items, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  raw JSONs -> {args.save_raw}/")

    df = merge_records(map_items, detail_items)
    print(f"\nTotal mesclado: {len(df)} registros "
          f"({df['latitude'].notna().sum()} com coords)")

    to_geopackage(df, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

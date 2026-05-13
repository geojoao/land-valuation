# Scraper Chaozao -> GeoPackage

Coleta imóveis rurais do site Chaozao combinando dois endpoints:

1. `GET /properties/all-map-properties` — lista leve com `id`, `code` e coordenadas DMS de **todos** os imóveis filtrados.
2. `GET /properties/combined-search` — detalhes ricos (preço, área, descrição, atributos, fotos, dono…) **paginado**.

Os dois resultados são mesclados pelo `id`, as coordenadas DMS (ex.: `23° 5' 57.13" S`) são convertidas para decimal, e o resultado final é exportado como **GeoPackage** (`.gpkg`, EPSG:4326).

## Instalação

```bash
pip install -r requirements.txt
```

> `geopandas` puxa `fiona`/`pyogrio` e `GDAL`. Se der ruim no Linux, usar conda:
> `conda install -c conda-forge geopandas`.

## Uso

```bash
# tudo que está à venda
python scrape_chaozao.py --out chaozao.gpkg

# só São Paulo
python scrape_chaozao.py --state "São Paulo" --out sp.gpkg

# teste rápido com poucas páginas
python scrape_chaozao.py --max-pages 2 --page-size 10 --out teste.gpkg

# salvando também os JSONs brutos
python scrape_chaozao.py --save-raw ./raw --out chaozao.gpkg
```

Filtros disponíveis (espelham os parâmetros de query da API):

`--type`, `--city`, `--state`, `--area-type`, `--min-price`, `--max-price`,
`--min-size`, `--max-size`, `--attributes`, `--title`, `--sort-by`.

## Saídas

- `chaozao.gpkg` — layer `properties`, geometria `Point` em EPSG:4326, com todas as colunas achatadas.
- `chaozao.no_geom.csv` — registros sem coordenada válida (raros, mas acontecem).

## Abrindo no QGIS

`Camada → Adicionar Camada → Adicionar Camada Vetorial` e aponta pro `.gpkg`. Os campos importantes para estilização: `price`, `converted_area_m2`, `principal_attribute`, `state`.

## Observações

- O endpoint do mapa retorna **todos** os imóveis numa única chamada (não pagina); por isso ele é bom para garantir cobertura completa de coordenadas.
- O `combined-search` pagina; o script detecta `totalPages` automaticamente quando a API devolve, ou para quando uma página vier com menos itens que `pageSize`.
- Há retry exponencial e tratamento de `429`. Aumente `--delay` se começar a ser bloqueado.
- Há descrições em HTML; o script já remove as tags antes de exportar.

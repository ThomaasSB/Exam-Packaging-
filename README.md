# kmeans-bigdata

Package Python de notre projet Big Data (M2 MLSD, Université Paris Cité), avec un k means séquentiel et un k means streaming

## Installation

```bash
pip install .
```

## Utilisation

```bash
kmeans-bigdata generer points.csv          # crée les données
kmeans-bigdata sequentiel points.csv -k 2  # k means séquentiel, résultats dans resultats.csv
kmeans-bigdata streaming                   # k means streaming
kmeans-bigdata -v streaming                # avec les logs
```

## Tests

```bash
pip install ".[dev]"
pytest
```

# Dynamisk programmering: rundtur genom EU:s huvudstäder

Projekt i kursen MA507G, Optimering för civilingenjörer. Programmet hittar den kortaste
rundturen från Stockholm genom EU:s 27 huvudstäder, fågelvägen, med dynamisk programmering
(Held–Karp, bakåtrekursion).

## Installera

```bash
pip install numpy numba
```

## Köra

```bash
python tsp_dp.py --n-max 12         # snabb provkörning, skriver results.json
python tsp_dp.py --n-max 27         # hela problemet, kräver cirka 7 GB minne
```

# ML4N - Project 8: DDoS attacks detection and characterization

## Struttura

```
ML4N_Project/
├── Documentazione/                   <- traccia spiegata, guida alle feature, readme del dataset
└── project/
    ├── analisi_dataset.ipynb         <- Section 1: esplorazione del dataset, pulizia, feature matrix finale
    ├── supervised_learning.ipynb     <- Section 2: classificazione (split per-flow e temporale, KNN, Random Forest)
    ├── section3_clustering.ipynb     <- Section 3: clustering (k-means e DBSCAN, distanza euclidea e coseno)
    ├── section4_start.ipynb          <- Section 4.1: i cluster spiegati con le label (classi nei cluster, purity, benign vicino agli attacchi)
    │                                    e sulle feature (profili, rumore di DBSCAN, pattern di attività: tempi e IP, classi divise)
    ├── anomaly_detection.ipynb       <- Section 4.2: anomaly detection addestrata sul solo traffico benigno
    ├── data/
    │   ├── ddos_dataset.csv          <- dataset originale (non modificarlo)
    │   └── ddos_pulito.csv           <- dataset pulito, scritto da analisi_dataset.ipynb: input di tutte le altre sezioni
    ├── src/
    │   └── preprocessing.py          <- codice dati condiviso: percorsi, classi, load_clean(), pipeline di
    │                                    pre-processing, matrici e partizioni finali del clustering, split
    ├── visualization/                <- codice delle figure: common.py (colori, ECDF, figure compatte)
    │                                    + un modulo per sezione (section1.py ... section4.py)
    └── report/
        ├── figures/                  <- GENERATE dal notebook (.pdf per LaTeX, .png per anteprima)
        ├── tables/                   <- GENERATE dal notebook (.tex)
        └── Latex/                    <- SCRITTO A MANO: il report
            ├── main.tex              <- file principale: compilare QUESTO
            ├── .latexmkrc            <- file ausiliari in Latex/build/
            └── sections/             <- una sezione del report per file
```

## Uso

Aprire i notebook di `project/` in VS Code o Jupyter, scegliere un kernel Python con i pacchetti dei
Requisiti e fare *Restart → Run All*. L'ordine è: prima `analisi_dataset.ipynb` (scrive
`data/ddos_pulito.csv`), poi gli altri in qualsiasi ordine. Nessun notebook scrive altri file: tabelle e
figure restano dentro i notebook; split e partizioni sono deterministici e vengono ricalcolati.

**Dataset pulito e codice condiviso nei notebook:**

```python
from src.preprocessing import load_clean, build_preprocessor, final_partitions
X, y, service = load_clean()          # feature, label, colonne di servizio (Timestamp, IP)
clusters = final_partitions(X)        # le 4 partizioni finali della Section 3, una riga per flusso
```

## Regole

1. Il file `data/ddos_dataset.csv` non si modifica: è il dato grezzo.
2. Non modificare a mano i file in `report/figures` e `report/tables`: si rigenerano dal notebook.
3. In LaTeX si scrive solo il testo, nei file di `report/Latex/sections/` (una sezione per file).
4. Prima di lavorare: `git pull`. Dopo: `git add`, `git commit`, `git push`.

## Compilare il report

- **VS Code + LaTeX Workshop**: aprire `project/report/Latex/main.tex` e salvare.
  Grazie alla riga `% !TEX root = ../main.tex` si può salvare anche mentre si modifica una sezione.
- **Terminale**: `cd project/report/Latex` e `latexmk main.tex`.
- **Overleaf**: caricare l'intera cartella `project/report/` (servono anche `figures/` e `tables/`)
  e impostare `Latex/main.tex` come *Main document*.

Il PDF esce in `project/report/Latex/main.pdf`, i file ausiliari in `project/report/Latex/build/`.

## Requisiti

```
python -m pip install pandas numpy matplotlib scikit-learn pillow jupyter
```

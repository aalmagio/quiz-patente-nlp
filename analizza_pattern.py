#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import csv


# ============================================================
# CONFIGURAZIONE
# ============================================================

INPUT_FILE = Path(
    "dataset_patente/dataset_quiz_patente.csv"
)

OUTPUT_DIR = Path(
    "analisi_patente"
)

MIN_OCCURRENCES = 20

NGRAM_RANGE = (1, 3)


# ============================================================
# LETTURA DATASET
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    sep=",",
    quotechar='"',
    quoting=csv.QUOTE_ALL
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# VALIDAZIONE BASE
# ============================================================

df = df[
    df["risposta"].isin(
        ["VERO", "FALSO"]
    )
].copy()

df["target_falso"] = (
    df["risposta"] == "FALSO"
).astype(int)


# ============================================================
# NORMALIZZAZIONE TESTO
# ============================================================

def normalizza_testo(testo):

    testo = str(testo).lower()

    # apostrofi tipografici
    testo = testo.replace("’", "'")

    # conserva lettere accentate e apostrofi
    testo = re.sub(
        r"[^a-zàèéìòù0-9'\s]",
        " ",
        testo
    )

    testo = re.sub(
        r"\s+",
        " ",
        testo
    )

    return testo.strip()


df["testo_norm"] = (
    df["testo"]
    .fillna("")
    .apply(normalizza_testo)
)


# ============================================================
# BASELINE
# ============================================================

n_totale = len(df)

n_falso = (
    df["risposta"] == "FALSO"
).sum()

n_vero = (
    df["risposta"] == "VERO"
).sum()

p_falso_base = (
    n_falso / n_totale
)


print()
print("=" * 60)
print("DATASET")
print("=" * 60)

print(
    f"Domande: {n_totale:,}"
)

print(
    f"VERO: {n_vero:,} "
    f"({n_vero / n_totale:.2%})"
)

print(
    f"FALSO: {n_falso:,} "
    f"({p_falso_base:.2%})"
)


# ============================================================
# ANALISI N-GRAM
# ============================================================

vectorizer = CountVectorizer(
    ngram_range=NGRAM_RANGE,
    binary=True,
    token_pattern=r"(?u)\b[\wàèéìòù']+\b",
    lowercase=False
)

X = vectorizer.fit_transform(
    df["testo_norm"]
)

patterns = (
    vectorizer
    .get_feature_names_out()
)


# ============================================================
# NUMERO DI DOMANDE CHE CONTENGONO OGNI PATTERN
# ============================================================

totali_pattern = (
    X.sum(axis=0)
    .A1
)


# ============================================================
# OCCORRENZE NEI FALSI
# ============================================================

mask_falso = (
    df["risposta"] == "FALSO"
).values

falso_pattern = (
    X[mask_falso]
    .sum(axis=0)
    .A1
)


# ============================================================
# OCCORRENZE NEI VERI
# ============================================================

mask_vero = (
    df["risposta"] == "VERO"
).values

vero_pattern = (
    X[mask_vero]
    .sum(axis=0)
    .A1
)


# ============================================================
# DATAFRAME RISULTATI
# ============================================================

risultati = pd.DataFrame({
    "pattern": patterns,
    "occorrenze": totali_pattern,
    "vero": vero_pattern,
    "falso": falso_pattern
})


# ============================================================
# FILTRO OCCORRENZE MINIME
# ============================================================

risultati = risultati[
    risultati["occorrenze"]
    >= MIN_OCCURRENCES
].copy()


# ============================================================
# PROBABILITÀ CONDIZIONATE
# ============================================================

risultati["p_falso"] = (
    risultati["falso"]
    / risultati["occorrenze"]
)

risultati["p_vero"] = (
    risultati["vero"]
    / risultati["occorrenze"]
)


# ============================================================
# LIFT
# ============================================================

risultati["lift_falso"] = (
    risultati["p_falso"]
    / p_falso_base
)

risultati["lift_vero"] = (
    risultati["p_vero"]
    / (1 - p_falso_base)
)


# ============================================================
# DISTANZA DALLA BASELINE
# ============================================================

risultati[
    "scostamento_falso"
] = (
    risultati["p_falso"]
    - p_falso_base
)


# ============================================================
# ORDINAMENTO
# ============================================================

verso_falso = (
    risultati
    .sort_values(
        [
            "lift_falso",
            "occorrenze"
        ],
        ascending=[
            False,
            False
        ]
    )
)

verso_vero = (
    risultati
    .sort_values(
        [
            "lift_vero",
            "occorrenze"
        ],
        ascending=[
            False,
            False
        ]
    )
)


# ============================================================
# SALVATAGGIO COMPLETO
# ============================================================

risultati.to_csv(
    OUTPUT_DIR
    / "pattern_completi.csv",
    index=False,
    encoding="utf-8-sig"
)

verso_falso.to_csv(
    OUTPUT_DIR
    / "pattern_verso_falso.csv",
    index=False,
    encoding="utf-8-sig"
)

verso_vero.to_csv(
    OUTPUT_DIR
    / "pattern_verso_vero.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# PAROLE CHE VOGLIAMO CONTROLLARE ESPLICITAMENTE
# ============================================================

pattern_interessanti = [
    "sempre",
    "mai",
    "solo",
    "soltanto",
    "esclusivamente",
    "obbligatoriamente",
    "assolutamente",
    "tutti",
    "tutte",
    "ogni",
    "in ogni caso",
    "in nessun caso",
    "può sempre",
    "deve sempre",
    "non può",
    "non deve",
    "è vietato",
    "è obbligatorio"
]


selezione = risultati[
    risultati["pattern"]
    .isin(pattern_interessanti)
].copy()

selezione = selezione.sort_values(
    "p_falso",
    ascending=False
)


print()
print("=" * 60)
print("PATTERN INTERESSANTI")
print("=" * 60)

if selezione.empty:

    print(
        "Nessun pattern trovato "
        "con la soglia impostata."
    )

else:

    print(
        selezione[
            [
                "pattern",
                "occorrenze",
                "vero",
                "falso",
                "p_falso",
                "lift_falso"
            ]
        ]
        .to_string(
            index=False,
            formatters={
                "p_falso":
                    "{:.2%}".format,

                "lift_falso":
                    "{:.2f}".format
            }
        )
    )


# ============================================================
# TOP 30 VERSO FALSO
# ============================================================

print()
print("=" * 60)
print("TOP 30 PATTERN ASSOCIATI A FALSO")
print("=" * 60)

print(
    verso_falso[
        [
            "pattern",
            "occorrenze",
            "p_falso",
            "lift_falso"
        ]
    ]
    .head(30)
    .to_string(
        index=False,
        formatters={
            "p_falso":
                "{:.2%}".format,

            "lift_falso":
                "{:.2f}".format
        }
    )
)


# ============================================================
# TOP 30 VERSO VERO
# ============================================================

print()
print("=" * 60)
print("TOP 30 PATTERN ASSOCIATI A VERO")
print("=" * 60)

print(
    verso_vero[
        [
            "pattern",
            "occorrenze",
            "p_vero",
            "lift_vero"
        ]
    ]
    .head(30)
    .to_string(
        index=False,
        formatters={
            "p_vero":
                "{:.2%}".format,

            "lift_vero":
                "{:.2f}".format
        }
    )
)
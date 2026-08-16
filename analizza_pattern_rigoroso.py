#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analisi rigorosa dei pattern linguistici nei quiz patente AB.

Input:
    dataset_quiz_patente.csv

Output:
    analisi_pattern/
        pattern_unigrammi.csv
        pattern_bigrammi.csv
        pattern_trigrammi.csv
        pattern_tutti.csv
        pattern_significativi.csv
        pattern_interessanti.csv
        pattern_interessanti_per_sezione.csv
        pattern_interessanti_per_immagine.csv
        robustezza_per_sezione.csv
        report_analisi.txt

Uso:

    python analizza_pattern_rigoroso.py dataset_patente/dataset_quiz_patente.csv

oppure:

    python analizza_pattern_rigoroso.py dataset_patente/dataset_quiz_patente.csv --output analisi_pattern
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import CountVectorizer


# ============================================================
# CONFIGURAZIONE
# ============================================================

# Frequenza minima per entrare nell'analisi generale
MIN_OCCURRENCES = 20

# Frequenza minima all'interno di una singola sezione
MIN_OCCURRENCES_SECTION = 5


# ============================================================
# PATTERN DEFINITI A PRIORI
# ============================================================

PATTERN_INTERESSANTI = [

    # Assoluti
    "sempre",
    "mai",
    "assolutamente",
    "esclusivamente",
    "soltanto",
    "solo",

    # Quantificatori
    "tutti",
    "tutte",
    "ogni",
    "nessuno",
    "nessuna",
    "qualsiasi",
    "qualunque",

    # Modali
    "può",
    "deve",

    # Negazione
    "non",

    # Costruzioni
    "deve sempre",
    "può sempre",
    "non può",
    "non deve",
    "è vietato",
    "è obbligatorio",
    "è consentito",
    "in ogni caso",
    "in nessun caso",
    "solo se",
]


# ============================================================
# FORMATTAZIONE ITALIANA PER I REPORT
# ============================================================

def intero_it(valore) -> str:
    """
    7106 -> 7.106
    """

    if pd.isna(valore):
        return "-"

    return (
        f"{int(valore):,}"
        .replace(",", ".")
    )


def decimale_it(
    valore,
    decimali: int = 2
) -> str:
    """
    1.2345 -> 1,23
    """

    if pd.isna(valore):
        return "-"

    if np.isinf(valore):
        return "∞"

    return (
        f"{float(valore):.{decimali}f}"
        .replace(".", ",")
    )


def percentuale(
    valore,
    decimali: int = 1
) -> str:
    """
    0.5015 -> 50,15%
    """

    if pd.isna(valore):
        return "-"

    return (
        f"{float(valore) * 100:.{decimali}f}%"
        .replace(".", ",")
    )


# ============================================================
# NORMALIZZAZIONE TESTO
# ============================================================

def normalizza_testo(
    testo: str | None
) -> str:
    """
    Normalizza il testo mantenendo le informazioni linguistiche.

    IMPORTANTE:
    non eliminiamo le stopword.

    Parole come:
        non
        può
        deve
        sempre
        mai

    sono proprio l'oggetto dell'analisi.
    """

    if testo is None:
        return ""

    testo = unicodedata.normalize(
        "NFKC",
        str(testo)
    )

    testo = testo.lower()

    testo = testo.replace(
        "’",
        "'"
    )

    testo = testo.replace(
        "¿",
        "'"
    )

    # l'isola -> l isola
    testo = testo.replace(
        "'",
        " "
    )

    # Conserviamo lettere italiane, numeri e spazi
    testo = re.sub(
        r"[^0-9a-zàèéìòù\s]",
        " ",
        testo
    )

    testo = re.sub(
        r"\s+",
        " ",
        testo
    )

    return testo.strip()


# ============================================================
# BENJAMINI-HOCHBERG
# ============================================================

def benjamini_hochberg(
    pvalues
) -> np.ndarray:
    """
    Correzione FDR Benjamini-Hochberg.

    I valori NaN o infiniti vengono trattati come p=1.
    """

    p = np.asarray(
        pvalues,
        dtype=float
    )

    if len(p) == 0:
        return np.array([])

    # Sicurezza
    p = np.where(
        np.isfinite(p),
        p,
        1.0
    )

    p = np.clip(
        p,
        0.0,
        1.0
    )

    n = len(p)

    ordine = np.argsort(
        p
    )

    p_ordinati = p[
        ordine
    ]

    rank = np.arange(
        1,
        n + 1
    )

    corretti = (
        p_ordinati
        * n
        / rank
    )

    # Monotonicità
    corretti = np.minimum.accumulate(
        corretti[::-1]
    )[::-1]

    corretti = np.minimum(
        corretti,
        1.0
    )

    risultato = np.empty(
        n
    )

    risultato[
        ordine
    ] = corretti

    return risultato


# ============================================================
# INTERVALLO DI WILSON
# ============================================================

def wilson_interval(
    successi: int,
    totale: int,
    z: float = 1.96
) -> tuple[float, float]:
    """
    Intervallo di Wilson al 95%.
    """

    if totale == 0:

        return (
            np.nan,
            np.nan
        )

    p = (
        successi
        / totale
    )

    denom = (
        1
        + z**2 / totale
    )

    centro = (
        p
        + z**2 / (2 * totale)
    ) / denom

    margine = (

        z
        * math.sqrt(

            p * (1 - p) / totale
            +
            z**2 / (4 * totale**2)

        )
        / denom
    )

    return (
        centro - margine,
        centro + margine
    )


# ============================================================
# STATISTICHE DI UN PATTERN
# ============================================================

def calcola_statistiche(
    pattern: str,
    ngram: int,
    falso_con: int,
    vero_con: int,
    falso_totale: int,
    vero_totale: int
) -> dict:

    totale = (
        falso_totale
        + vero_totale
    )

    con_pattern = (
        falso_con
        + vero_con
    )

    falso_senza = (
        falso_totale
        - falso_con
    )

    vero_senza = (
        vero_totale
        - vero_con
    )


    # ========================================================
    # BASELINE
    # ========================================================

    baseline_falso = (

        falso_totale
        / totale

        if totale
        else np.nan
    )

    baseline_vero = (

        vero_totale
        / totale

        if totale
        else np.nan
    )


    # ========================================================
    # PATTERN CON ZERO OCCORRENZE
    # ========================================================

    if con_pattern == 0:

        return {

            "pattern":
                pattern,

            "ngram":
                ngram,

            "occorrenze":
                0,

            "vero":
                0,

            "falso":
                0,

            "p_vero":
                np.nan,

            "p_falso":
                np.nan,

            "baseline_falso":
                baseline_falso,

            "delta_falso":
                np.nan,

            "lift_vero":
                np.nan,

            "lift_falso":
                np.nan,

            "odds_ratio_falso":
                np.nan,

            "log_odds_falso":
                np.nan,

            "or_ci95_low":
                np.nan,

            "or_ci95_high":
                np.nan,

            # Nessuna associazione da testare
            "p_fisher":
                1.0,

            "classe_suggerita":
                "N/D",

            "affidabilita":
                np.nan,

            "wilson_low":
                np.nan,

            "wilson_high":
                np.nan,

            "copertura":
                0.0,
        }


    # ========================================================
    # PROBABILITÀ
    # ========================================================

    p_falso = (
        falso_con
        / con_pattern
    )

    p_vero = (
        vero_con
        / con_pattern
    )


    # ========================================================
    # LIFT
    # ========================================================

    lift_falso = (

        p_falso
        / baseline_falso

        if baseline_falso
        else np.nan
    )

    lift_vero = (

        p_vero
        / baseline_vero

        if baseline_vero
        else np.nan
    )


    # ========================================================
    # DIFFERENZA RISPETTO ALLA BASELINE
    # ========================================================

    delta_falso = (
        p_falso
        - baseline_falso
    )


    # ========================================================
    # FISHER EXACT TEST
    # ========================================================
    #
    #                    FALSO     VERO
    #
    # con pattern          a         b
    # senza pattern        c         d
    #

    tabella = [

        [
            falso_con,
            vero_con
        ],

        [
            falso_senza,
            vero_senza
        ]
    ]


    fisher_result = fisher_exact(
        tabella,
        alternative="two-sided"
    )

    odds_ratio = float(
        fisher_result.statistic
    )

    p_fisher = float(
        fisher_result.pvalue
    )


    if not np.isfinite(
        p_fisher
    ):

        p_fisher = 1.0


    # ========================================================
    # LOG ODDS RATIO + IC 95%
    # ========================================================
    #
    # Se una cella è zero usiamo la correzione
    # Haldane-Anscombe (+0,5).
    #

    a = float(
        falso_con
    )

    b = float(
        vero_con
    )

    c = float(
        falso_senza
    )

    d = float(
        vero_senza
    )


    if min(
        a,
        b,
        c,
        d
    ) == 0:

        a += 0.5
        b += 0.5
        c += 0.5
        d += 0.5


    log_odds = math.log(

        (a * d)
        /
        (b * c)
    )


    se_log_odds = math.sqrt(

        1 / a
        +
        1 / b
        +
        1 / c
        +
        1 / d
    )


    or_ci_low = math.exp(

        log_odds
        -
        1.96 * se_log_odds
    )


    or_ci_high = math.exp(

        log_odds
        +
        1.96 * se_log_odds
    )


    # ========================================================
    # EURISTICA
    # ========================================================

    if p_falso >= p_vero:

        classe_suggerita = (
            "FALSO"
        )

        successi = (
            falso_con
        )

    else:

        classe_suggerita = (
            "VERO"
        )

        successi = (
            vero_con
        )


    affidabilita = (
        successi
        / con_pattern
    )


    # ========================================================
    # WILSON
    # ========================================================

    wilson_low, wilson_high = (
        wilson_interval(
            successi,
            con_pattern
        )
    )


    # ========================================================
    # COPERTURA
    # ========================================================

    copertura = (

        con_pattern
        / totale

        if totale
        else np.nan
    )


    # ========================================================
    # RISULTATO
    # ========================================================

    return {

        "pattern":
            pattern,

        "ngram":
            ngram,

        "occorrenze":
            con_pattern,

        "vero":
            vero_con,

        "falso":
            falso_con,

        "p_vero":
            p_vero,

        "p_falso":
            p_falso,

        "baseline_falso":
            baseline_falso,

        "delta_falso":
            delta_falso,

        "lift_vero":
            lift_vero,

        "lift_falso":
            lift_falso,

        "odds_ratio_falso":
            odds_ratio,

        "log_odds_falso":
            log_odds,

        "or_ci95_low":
            or_ci_low,

        "or_ci95_high":
            or_ci_high,

        "p_fisher":
            p_fisher,

        "classe_suggerita":
            classe_suggerita,

        "affidabilita":
            affidabilita,

        "wilson_low":
            wilson_low,

        "wilson_high":
            wilson_high,

        "copertura":
            copertura,
    }


# ============================================================
# ANALISI N-GRAM
# ============================================================

def analizza_ngram(
    df: pd.DataFrame,
    ngram: int
) -> pd.DataFrame:

    vectorizer = CountVectorizer(

        ngram_range=(
            ngram,
            ngram
        ),

        binary=True,

        min_df=MIN_OCCURRENCES,

        lowercase=False,

        # Include anche token di una sola lettera
        # e quindi, ad esempio, "è"
        token_pattern=r"(?u)\b\w+\b"
    )


    X = vectorizer.fit_transform(
        df["testo_norm"]
    )


    patterns = (
        vectorizer
        .get_feature_names_out()
    )


    mask_falso = (

        df[
            "risposta"
        ]
        .eq(
            "FALSO"
        )
        .to_numpy()
    )


    mask_vero = (

        df[
            "risposta"
        ]
        .eq(
            "VERO"
        )
        .to_numpy()
    )


    falso_totale = int(
        mask_falso.sum()
    )

    vero_totale = int(
        mask_vero.sum()
    )


    falso_pattern = (

        X[
            mask_falso
        ]
        .sum(
            axis=0
        )
        .A1
        .astype(int)
    )


    vero_pattern = (

        X[
            mask_vero
        ]
        .sum(
            axis=0
        )
        .A1
        .astype(int)
    )


    risultati = []


    for i, pattern in enumerate(
        patterns
    ):

        statistiche = calcola_statistiche(

            pattern=
                pattern,

            ngram=
                ngram,

            falso_con=
                int(
                    falso_pattern[i]
                ),

            vero_con=
                int(
                    vero_pattern[i]
                ),

            falso_totale=
                falso_totale,

            vero_totale=
                vero_totale
        )

        risultati.append(
            statistiche
        )


    risultato = pd.DataFrame(
        risultati
    )


    risultato[
        "q_bh_tipo"
    ] = benjamini_hochberg(

        risultato[
            "p_fisher"
        ].to_numpy()
    )


    return risultato


# ============================================================
# REGEX PER PATTERN ESPLICITI
# ============================================================

def crea_regex_pattern(
    pattern: str
) -> re.Pattern:

    pattern_norm = normalizza_testo(
        pattern
    )

    parole = (
        pattern_norm.split()
    )

    corpo = r"\s+".join(

        re.escape(
            parola
        )

        for parola in parole
    )

    return re.compile(
        rf"(?<!\w){corpo}(?!\w)"
    )


def mask_pattern(
    serie: pd.Series,
    pattern: str
) -> pd.Series:

    regex = crea_regex_pattern(
        pattern
    )

    return serie.str.contains(
        regex,
        na=False
    )


# ============================================================
# ANALISI PATTERN DEFINITI A PRIORI
# ============================================================

def analizza_pattern_interessanti(
    df: pd.DataFrame
) -> pd.DataFrame:

    falso_totale = int(

        df[
            "risposta"
        ]
        .eq(
            "FALSO"
        )
        .sum()
    )


    vero_totale = int(

        df[
            "risposta"
        ]
        .eq(
            "VERO"
        )
        .sum()
    )


    risultati = []


    for pattern in PATTERN_INTERESSANTI:

        mask = mask_pattern(

            df[
                "testo_norm"
            ],

            pattern
        )


        falso_con = int(

            (
                mask
                &
                df[
                    "risposta"
                ]
                .eq(
                    "FALSO"
                )
            )
            .sum()
        )


        vero_con = int(

            (
                mask
                &
                df[
                    "risposta"
                ]
                .eq(
                    "VERO"
                )
            )
            .sum()
        )


        statistiche = calcola_statistiche(

            pattern=
                pattern,

            ngram=
                len(
                    normalizza_testo(
                        pattern
                    ).split()
                ),

            falso_con=
                falso_con,

            vero_con=
                vero_con,

            falso_totale=
                falso_totale,

            vero_totale=
                vero_totale
        )


        risultati.append(
            statistiche
        )


    risultato = pd.DataFrame(
        risultati
    )


    risultato[
        "q_bh_interessanti"
    ] = benjamini_hochberg(

        risultato[
            "p_fisher"
        ].to_numpy()
    )


    return risultato


# ============================================================
# ANALISI PER SEZIONE
# ============================================================

def analizza_per_sezione(
    df: pd.DataFrame
) -> pd.DataFrame:

    risultati = []


    for sezione, gruppo in df.groupby(
        "sezione"
    ):

        falso_totale = int(

            gruppo[
                "risposta"
            ]
            .eq(
                "FALSO"
            )
            .sum()
        )


        vero_totale = int(

            gruppo[
                "risposta"
            ]
            .eq(
                "VERO"
            )
            .sum()
        )


        for pattern in PATTERN_INTERESSANTI:

            mask = mask_pattern(

                gruppo[
                    "testo_norm"
                ],

                pattern
            )


            falso_con = int(

                (
                    mask
                    &
                    gruppo[
                        "risposta"
                    ]
                    .eq(
                        "FALSO"
                    )
                )
                .sum()
            )


            vero_con = int(

                (
                    mask
                    &
                    gruppo[
                        "risposta"
                    ]
                    .eq(
                        "VERO"
                    )
                )
                .sum()
            )


            occorrenze = (
                falso_con
                + vero_con
            )


            if (
                occorrenze
                < MIN_OCCURRENCES_SECTION
            ):

                continue


            statistiche = calcola_statistiche(

                pattern=
                    pattern,

                ngram=
                    len(
                        normalizza_testo(
                            pattern
                        ).split()
                    ),

                falso_con=
                    falso_con,

                vero_con=
                    vero_con,

                falso_totale=
                    falso_totale,

                vero_totale=
                    vero_totale
            )


            statistiche[
                "sezione"
            ] = sezione


            statistiche[
                "n_domande_sezione"
            ] = len(
                gruppo
            )


            risultati.append(
                statistiche
            )


    return pd.DataFrame(
        risultati
    )


# ============================================================
# ROBUSTEZZA TRA LE SEZIONI
# ============================================================

def calcola_robustezza_sezioni(
    df_sezioni: pd.DataFrame
) -> pd.DataFrame:

    if df_sezioni.empty:

        return pd.DataFrame()


    risultati = []


    for pattern, gruppo in df_sezioni.groupby(
        "pattern"
    ):

        n_sezioni = len(
            gruppo
        )


        verso_falso = int(

            (
                gruppo[
                    "classe_suggerita"
                ]
                == "FALSO"
            )
            .sum()
        )


        verso_vero = int(

            (
                gruppo[
                    "classe_suggerita"
                ]
                == "VERO"
            )
            .sum()
        )


        if verso_falso >= verso_vero:

            direzione_prevalente = (
                "FALSO"
            )

            coerenti = (
                verso_falso
            )

        else:

            direzione_prevalente = (
                "VERO"
            )

            coerenti = (
                verso_vero
            )


        risultati.append({

            "pattern":
                pattern,

            "sezioni_analizzabili":
                n_sezioni,

            "sezioni_verso_falso":
                verso_falso,

            "sezioni_verso_vero":
                verso_vero,

            "direzione_prevalente":
                direzione_prevalente,

            "coerenza_direzione":
                coerenti
                / n_sezioni,

            "occorrenze_totali_sezioni":
                int(
                    gruppo[
                        "occorrenze"
                    ].sum()
                ),

            "p_falso_medio_sezioni":
                gruppo[
                    "p_falso"
                ].mean(),

            "p_falso_mediano_sezioni":
                gruppo[
                    "p_falso"
                ].median(),
        })


    risultato = pd.DataFrame(
        risultati
    )


    return risultato.sort_values(

        [
            "coerenza_direzione",
            "sezioni_analizzabili"
        ],

        ascending=[
            False,
            False
        ]
    )


# ============================================================
# ANALISI CON/SENZA RIFERIMENTO A IMMAGINE
# ============================================================

def analizza_per_immagine(
    df: pd.DataFrame
) -> pd.DataFrame:

    risultati = []


    for valore, gruppo in df.groupby(
        "riferimento_immagine_testuale"
    ):

        falso_totale = int(

            gruppo[
                "risposta"
            ]
            .eq(
                "FALSO"
            )
            .sum()
        )


        vero_totale = int(

            gruppo[
                "risposta"
            ]
            .eq(
                "VERO"
            )
            .sum()
        )


        for pattern in PATTERN_INTERESSANTI:

            mask = mask_pattern(

                gruppo[
                    "testo_norm"
                ],

                pattern
            )


            falso_con = int(

                (
                    mask
                    &
                    gruppo[
                        "risposta"
                    ]
                    .eq(
                        "FALSO"
                    )
                )
                .sum()
            )


            vero_con = int(

                (
                    mask
                    &
                    gruppo[
                        "risposta"
                    ]
                    .eq(
                        "VERO"
                    )
                )
                .sum()
            )


            if (
                falso_con
                + vero_con
                == 0
            ):

                continue


            statistiche = calcola_statistiche(

                pattern=
                    pattern,

                ngram=
                    len(
                        normalizza_testo(
                            pattern
                        ).split()
                    ),

                falso_con=
                    falso_con,

                vero_con=
                    vero_con,

                falso_totale=
                    falso_totale,

                vero_totale=
                    vero_totale
            )


            statistiche[
                "riferimento_immagine_testuale"
            ] = valore


            statistiche[
                "n_domande_gruppo"
            ] = len(
                gruppo
            )


            risultati.append(
                statistiche
            )


    return pd.DataFrame(
        risultati
    )


# ============================================================
# SALVATAGGIO CSV
# ============================================================

def salva_csv(
    df: pd.DataFrame,
    path: Path
) -> None:
    """
    Salva il CSV in formato adatto a Excel con impostazioni italiane:

    - separatore campi: ;
    - separatore decimale: ,
    - codifica UTF-8 con BOM
    - campi racchiusi tra doppi apici
    """

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        sep=";",
        decimal=",",
        quoting=csv.QUOTE_ALL,
        quotechar='"',
        doublequote=True,
        lineterminator="\n"
    )


# ============================================================
# REPORT
# ============================================================

def crea_report(
    df: pd.DataFrame,
    tutti: pd.DataFrame,
    interessanti: pd.DataFrame,
    robustezza: pd.DataFrame
) -> str:

    righe = []


    # ========================================================
    # INTESTAZIONE
    # ========================================================

    righe.append(
        "ANALISI LINGUISTICA QUIZ PATENTE"
    )

    righe.append(
        "=" * 78
    )

    righe.append("")


    # ========================================================
    # DATASET
    # ========================================================

    n = len(
        df
    )


    n_vero = int(

        df[
            "risposta"
        ]
        .eq(
            "VERO"
        )
        .sum()
    )


    n_falso = int(

        df[
            "risposta"
        ]
        .eq(
            "FALSO"
        )
        .sum()
    )


    righe.append(
        f"Domande analizzate: {intero_it(n)}"
    )


    righe.append(

        f"VERO: "
        f"{intero_it(n_vero)} "
        f"({percentuale(n_vero / n, 2)})"
    )


    righe.append(

        f"FALSO: "
        f"{intero_it(n_falso)} "
        f"({percentuale(n_falso / n, 2)})"
    )


    righe.append("")


    # ========================================================
    # PATTERN ANALIZZATI
    # ========================================================

    righe.append(
        "PATTERN ANALIZZATI"
    )

    righe.append(
        "-" * 78
    )


    for tipo in [
        1,
        2,
        3
    ]:

        numero = int(

            (
                tutti[
                    "ngram"
                ]
                == tipo
            )
            .sum()
        )


        nome = {

            1:
                "Unigrammi",

            2:
                "Bigrammi",

            3:
                "Trigrammi"

        }[
            tipo
        ]


        righe.append(

            f"{nome}: "
            f"{intero_it(numero)}"
        )


    significativi = tutti[

        tutti[
            "q_bh_globale"
        ]
        <= 0.05

    ]


    righe.append(

        "Pattern significativi dopo FDR globale: "
        f"{intero_it(len(significativi))}"
    )


    righe.append("")


    # ========================================================
    # PATTERN DEFINITI A PRIORI
    # ========================================================

    righe.append(
        "PATTERN DEFINITI A PRIORI"
    )

    righe.append(
        "-" * 78
    )


    ordinati = interessanti.sort_values(

        [
            "affidabilita",
            "occorrenze"
        ],

        ascending=[
            False,
            False
        ],

        na_position="last"
    )


    for _, riga in ordinati.iterrows():

        sig = (

            "SÌ"

            if (
                riga[
                    "q_bh_interessanti"
                ]
                <= 0.05
            )

            else "NO"
        )


        righe.append(

            f"{riga['pattern']:<20} "
            f"N={intero_it(riga['occorrenze']):>6}  "
            f"F={percentuale(riga['p_falso']):>7}  "
            f"→ {riga['classe_suggerita']:<5}  "
            f"aff={percentuale(riga['affidabilita']):>7}  "
            f"WilsonLow={percentuale(riga['wilson_low']):>7}  "
            f"q<0,05={sig}"
        )


    righe.append("")


    # ========================================================
    # TOP ASSOCIATI A FALSO
    # ========================================================

    righe.append(
        "TOP 25 PATTERN ASSOCIATI A FALSO"
    )

    righe.append(
        "-" * 78
    )


    top_falso = (

        tutti[

            (
                tutti[
                    "classe_suggerita"
                ]
                == "FALSO"
            )

            &

            (
                tutti[
                    "q_bh_globale"
                ]
                <= 0.05
            )
        ]

        .sort_values(

            [
                "wilson_low",
                "occorrenze"
            ],

            ascending=[
                False,
                False
            ]
        )

        .head(25)
    )


    for _, riga in top_falso.iterrows():

        righe.append(

            f"{riga['pattern']:<35} "
            f"N={intero_it(riga['occorrenze']):>6} "
            f"F={percentuale(riga['p_falso']):>7} "
            f"WilsonLow={percentuale(riga['wilson_low']):>7} "
            f"OR={decimale_it(riga['odds_ratio_falso'], 2):>7}"
        )


    righe.append("")


    # ========================================================
    # TOP ASSOCIATI A VERO
    # ========================================================

    righe.append(
        "TOP 25 PATTERN ASSOCIATI A VERO"
    )

    righe.append(
        "-" * 78
    )


    top_vero = (

        tutti[

            (
                tutti[
                    "classe_suggerita"
                ]
                == "VERO"
            )

            &

            (
                tutti[
                    "q_bh_globale"
                ]
                <= 0.05
            )
        ]

        .sort_values(

            [
                "wilson_low",
                "occorrenze"
            ],

            ascending=[
                False,
                False
            ]
        )

        .head(25)
    )


    for _, riga in top_vero.iterrows():

        righe.append(

            f"{riga['pattern']:<35} "
            f"N={intero_it(riga['occorrenze']):>6} "
            f"V={percentuale(riga['p_vero']):>7} "
            f"WilsonLow={percentuale(riga['wilson_low']):>7} "
            f"OR_F={decimale_it(riga['odds_ratio_falso'], 2):>7}"
        )


    # ========================================================
    # ROBUSTEZZA TRA LE SEZIONI
    # ========================================================

    if not robustezza.empty:

        righe.append("")

        righe.append(
            "COERENZA DEI PATTERN TRA LE SEZIONI"
        )

        righe.append(
            "-" * 78
        )


        for _, riga in robustezza.iterrows():

            righe.append(

                f"{riga['pattern']:<20} "
                f"sezioni={intero_it(riga['sezioni_analizzabili']):>3} "
                f"→ {riga['direzione_prevalente']:<5} "
                f"coerenza={percentuale(riga['coerenza_direzione']):>7}"
            )


    return "\n".join(
        righe
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Analizza i pattern linguistici "
            "dei quiz patente AB."
        )
    )


    parser.add_argument(

        "csv",

        type=Path,

        help=(
            "Percorso di dataset_quiz_patente.csv"
        )
    )


    parser.add_argument(

        "--output",

        type=Path,

        default=Path(
            "analisi_pattern"
        ),

        help=(
            "Cartella di output "
            "(default: analisi_pattern)"
        )
    )


    args = parser.parse_args()


    input_path = (
        args.csv
    )

    output_dir = (
        args.output
    )


    # ========================================================
    # CONTROLLO INPUT
    # ========================================================

    if not input_path.exists():

        raise FileNotFoundError(

            f"File non trovato: "
            f"{input_path}"
        )


    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )


    # ========================================================
    # LETTURA DATASET
    # ========================================================

    print(
        f"Lettura dataset: {input_path}"
    )


    df = pd.read_csv(

        input_path,

        encoding="utf-8-sig"
    )


    colonne_obbligatorie = {

        "id_domanda",
        "id_quesito",
        "sezione",
        "testo",
        "risposta",
        "riferimento_immagine_testuale"
    }


    mancanti = (

        colonne_obbligatorie
        -
        set(
            df.columns
        )
    )


    if mancanti:

        raise ValueError(

            "Colonne mancanti nel dataset: "
            +
            ", ".join(
                sorted(
                    mancanti
                )
            )
        )


    # ========================================================
    # SOLO VERO / FALSO
    # ========================================================

    df = df[

        df[
            "risposta"
        ]
        .isin(
            [
                "VERO",
                "FALSO"
            ]
        )

    ].copy()


    # ========================================================
    # BOOLEANO IMMAGINE
    # ========================================================

    if (
        df[
            "riferimento_immagine_testuale"
        ].dtype
        != bool
    ):

        df[
            "riferimento_immagine_testuale"
        ] = (

            df[
                "riferimento_immagine_testuale"
            ]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                    "vero"
                ]
            )
        )


    # ========================================================
    # TESTO NORMALIZZATO
    # ========================================================

    print(
        "Normalizzazione testi..."
    )


    df[
        "testo_norm"
    ] = (

        df[
            "testo"
        ]
        .fillna("")
        .apply(
            normalizza_testo
        )
    )


    # ========================================================
    # UNIGRAMMI
    # ========================================================

    print(
        "Analisi unigrammi..."
    )


    unigrammi = analizza_ngram(
        df,
        1
    )


    # ========================================================
    # BIGRAMMI
    # ========================================================

    print(
        "Analisi bigrammi..."
    )


    bigrammi = analizza_ngram(
        df,
        2
    )


    # ========================================================
    # TRIGRAMMI
    # ========================================================

    print(
        "Analisi trigrammi..."
    )


    trigrammi = analizza_ngram(
        df,
        3
    )


    # ========================================================
    # TUTTI I PATTERN
    # ========================================================

    tutti = pd.concat(

        [
            unigrammi,
            bigrammi,
            trigrammi
        ],

        ignore_index=True
    )


    # Correzione globale per confronti multipli
    tutti[
        "q_bh_globale"
    ] = benjamini_hochberg(

        tutti[
            "p_fisher"
        ].to_numpy()
    )


    # Riotteniamo le tre tabelle con anche q_bh_globale

    unigrammi = tutti[

        tutti[
            "ngram"
        ]
        == 1

    ].copy()


    bigrammi = tutti[

        tutti[
            "ngram"
        ]
        == 2

    ].copy()


    trigrammi = tutti[

        tutti[
            "ngram"
        ]
        == 3

    ].copy()


    # ========================================================
    # PATTERN DEFINITI A PRIORI
    # ========================================================

    print(
        "Analisi pattern definiti a priori..."
    )


    interessanti = (
        analizza_pattern_interessanti(
            df
        )
    )


    # ========================================================
    # ANALISI PER SEZIONE
    # ========================================================

    print(
        "Analisi per sezione..."
    )


    per_sezione = (
        analizza_per_sezione(
            df
        )
    )


    robustezza = (
        calcola_robustezza_sezioni(
            per_sezione
        )
    )


    # ========================================================
    # ANALISI IMMAGINE / NON IMMAGINE
    # ========================================================

    print(
        "Analisi con/senza riferimento a immagine..."
    )


    per_immagine = (
        analizza_per_immagine(
            df
        )
    )


    # ========================================================
    # PATTERN STATISTICAMENTE SIGNIFICATIVI
    # ========================================================

    significativi = (

        tutti[

            tutti[
                "q_bh_globale"
            ]
            <= 0.05

        ]

        .copy()

        .sort_values(

            [
                "wilson_low",
                "occorrenze"
            ],

            ascending=[
                False,
                False
            ],

            na_position="last"
        )
    )


    # ========================================================
    # SALVATAGGIO CSV
    # ========================================================

    print(
        "Salvataggio risultati..."
    )


    salva_csv(

        unigrammi,

        output_dir
        / "pattern_unigrammi.csv"
    )


    salva_csv(

        bigrammi,

        output_dir
        / "pattern_bigrammi.csv"
    )


    salva_csv(

        trigrammi,

        output_dir
        / "pattern_trigrammi.csv"
    )


    salva_csv(

        tutti,

        output_dir
        / "pattern_tutti.csv"
    )


    salva_csv(

        significativi,

        output_dir
        / "pattern_significativi.csv"
    )


    salva_csv(

        interessanti,

        output_dir
        / "pattern_interessanti.csv"
    )


    salva_csv(

        per_sezione,

        output_dir
        / "pattern_interessanti_per_sezione.csv"
    )


    salva_csv(

        per_immagine,

        output_dir
        / "pattern_interessanti_per_immagine.csv"
    )


    salva_csv(

        robustezza,

        output_dir
        / "robustezza_per_sezione.csv"
    )


    # ========================================================
    # REPORT
    # ========================================================

    report = crea_report(

        df=
            df,

        tutti=
            tutti,

        interessanti=
            interessanti,

        robustezza=
            robustezza
    )


    report_path = (

        output_dir
        / "report_analisi.txt"
    )


    report_path.write_text(

        report,

        encoding="utf-8"
    )


    # ========================================================
    # OUTPUT CONSOLE
    # ========================================================

    print()
    print(report)
    print()

    print(
        f"Risultati salvati in: "
        f"{output_dir.resolve()}"
    )


# ============================================================
# AVVIO
# ============================================================

if __name__ == "__main__":

    main()
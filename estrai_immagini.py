#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Estrazione delle figure del listato ministeriale e associazione
alla singola domanda.

Il PDF dispone ogni domanda su una riga di tabella:

    Numero domanda | Testo domanda | Risposta Corretta | Immagine

La colonna Immagine si trova sempre nella stessa fascia orizzontale
(x ~ 465-546). L'associazione immagine -> domanda e' quindi puramente
geometrica: si accoppia ogni figura alla riga con cui condivide la
fascia verticale.

Input:
    PDF ministeriale
    dataset_quiz_patente.csv (prodotto da estrai_quiz_patente.py)

Output:
    immagini/<file>.png
    dataset_quiz_patente_immagini.csv
    report_immagini.txt

Uso:
    python estrai_immagini.py "domande AB italiano 23 04 2025.pdf"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pymupdf


# ============================================================
# CONFIGURAZIONE GEOMETRICA
# ============================================================

# Le figure delle domande stanno nell'ultima colonna della tabella.
# Il logo del Ministero, in testa alla pagina, sta molto piu' a
# sinistra (x ~ 275) e va escluso.
X_MINIMA_COLONNA_IMMAGINE = 400.0

# Tolleranza verticale nell'accoppiamento figura / riga.
# Il passo fra due righe consecutive e' 86 punti; la figura parte
# circa 1,5 punti sotto il numero della domanda.
TOLLERANZA_VERTICALE = 40.0

# Numero della domanda: prima colonna della tabella.
X_MASSIMA_COLONNA_NUMERO = 70.0

RE_NUMERO_DOMANDA = re.compile(r"^\s*(\d{5})\s*$")


# ============================================================
# RIGHE DELLA TABELLA
# ============================================================

def leggi_righe_domanda(
    pagina: pymupdf.Page
) -> list[tuple[int, float]]:
    """
    Restituisce le coppie (id_domanda, y) delle righe presenti
    nella pagina, ordinate dall'alto verso il basso.
    """

    righe: list[tuple[int, float]] = []

    for blocco in pagina.get_text("dict")["blocks"]:

        if blocco["type"] != 0:
            continue

        for linea in blocco["lines"]:

            x0, y0, _, _ = linea["bbox"]

            if x0 > X_MASSIMA_COLONNA_NUMERO:
                continue

            testo = "".join(
                span["text"]
                for span in linea["spans"]
            )

            match = RE_NUMERO_DOMANDA.match(testo)

            if match:
                righe.append(
                    (int(match.group(1)), y0)
                )

    righe.sort(key=lambda coppia: coppia[1])

    return righe


# ============================================================
# FIGURE DELLA PAGINA
# ============================================================

def leggi_figure(
    pagina: pymupdf.Page
) -> list[tuple[int, float]]:
    """
    Restituisce le coppie (xref, y) delle figure collocate nella
    colonna Immagine, escluso il logo di intestazione.
    """

    figure: list[tuple[int, float]] = []

    for posizionamento in pagina.get_image_info(xrefs=True):

        x0, y0, _, _ = posizionamento["bbox"]

        if x0 < X_MINIMA_COLONNA_IMMAGINE:
            continue

        xref = posizionamento["xref"]

        # xref == 0 indica un'immagine inline non referenziabile:
        # non e' estraibile con extract_image e va segnalata.
        if xref <= 0:
            continue

        figure.append((xref, y0))

    figure.sort(key=lambda coppia: coppia[1])

    return figure


# ============================================================
# ACCOPPIAMENTO
# ============================================================

def accoppia(
    righe: list[tuple[int, float]],
    figure: list[tuple[int, float]],
) -> dict[int, int]:
    """
    Associa ogni id_domanda all'xref della figura sulla sua riga.

    L'accoppiamento e' 1:1 e greedy sulla distanza verticale:
    ogni figura viene assegnata alla riga piu' vicina ancora libera,
    purche' entro TOLLERANZA_VERTICALE.
    """

    assegnazioni: dict[int, int] = {}
    righe_occupate: set[int] = set()

    for xref, y_figura in figure:

        migliore_id = None
        migliore_distanza = TOLLERANZA_VERTICALE

        for indice, (id_domanda, y_riga) in enumerate(righe):

            if indice in righe_occupate:
                continue

            distanza = abs(y_figura - y_riga)

            if distanza < migliore_distanza:
                migliore_distanza = distanza
                migliore_id = (indice, id_domanda)

        if migliore_id is not None:
            indice, id_domanda = migliore_id
            righe_occupate.add(indice)
            assegnazioni[id_domanda] = xref

    return assegnazioni


# ============================================================
# ESTRAZIONE
# ============================================================

def estrai(
    pdf_path: Path,
    cartella_immagini: Path,
) -> tuple[pd.DataFrame, dict]:

    documento = pymupdf.open(pdf_path)

    cartella_immagini.mkdir(parents=True, exist_ok=True)

    # xref -> nome file gia' scritto su disco
    file_per_xref: dict[int, str] = {}

    # hash del contenuto -> nome file, per non duplicare la stessa
    # figura salvata sotto xref diversi
    file_per_hash: dict[str, str] = {}

    associazioni: list[dict] = []

    diagnostica = {
        "pagine": len(documento),
        "figure_totali": 0,
        "figure_non_accoppiate": 0,
        "righe_senza_figura": 0,
        "xref_non_estraibili": 0,
    }

    for numero_pagina, pagina in enumerate(documento, start=1):

        righe = leggi_righe_domanda(pagina)
        figure = leggi_figure(pagina)

        diagnostica["figure_totali"] += len(figure)

        assegnazioni = accoppia(righe, figure)

        diagnostica["figure_non_accoppiate"] += (
            len(figure) - len(assegnazioni)
        )

        diagnostica["righe_senza_figura"] += (
            len(righe) - len(assegnazioni)
        )

        for id_domanda, xref in assegnazioni.items():

            if xref not in file_per_xref:

                try:
                    immagine = documento.extract_image(xref)

                except Exception:
                    diagnostica["xref_non_estraibili"] += 1
                    continue

                contenuto = immagine["image"]
                estensione = immagine["ext"]

                impronta = hashlib.sha1(contenuto).hexdigest()[:16]

                if impronta in file_per_hash:
                    file_per_xref[xref] = file_per_hash[impronta]

                else:
                    nome_file = f"fig_{impronta}.{estensione}"

                    (cartella_immagini / nome_file).write_bytes(
                        contenuto
                    )

                    file_per_hash[impronta] = nome_file
                    file_per_xref[xref] = nome_file

            associazioni.append({
                "id_domanda": id_domanda,
                "xref_immagine": xref,
                "file_immagine": file_per_xref[xref],
                "pagina_immagine": numero_pagina,
            })

    documento.close()

    diagnostica["file_scritti"] = len(file_per_hash)
    diagnostica["xref_distinti"] = len(file_per_xref)

    return pd.DataFrame(associazioni), diagnostica


# ============================================================
# REPORT
# ============================================================

def crea_report(
    df: pd.DataFrame,
    diagnostica: dict,
) -> str:

    righe: list[str] = []

    righe.append("REPORT ESTRAZIONE IMMAGINI")
    righe.append("=" * 60)
    righe.append("")

    righe.append(f"Pagine elaborate: {diagnostica['pagine']:,}")

    righe.append(
        f"Figure individuate nella colonna Immagine: "
        f"{diagnostica['figure_totali']:,}"
    )

    righe.append(
        f"Figure accoppiate a una domanda: "
        f"{diagnostica['accoppiate']:,}"
    )

    righe.append(
        f"Figure non accoppiate: "
        f"{diagnostica['figure_non_accoppiate']:,}"
    )

    righe.append(
        f"Righe domanda senza figura: "
        f"{diagnostica['righe_senza_figura']:,}"
    )

    righe.append(
        f"xref non estraibili: "
        f"{diagnostica['xref_non_estraibili']:,}"
    )

    righe.append("")
    righe.append("FILE SU DISCO")
    righe.append("-" * 60)

    righe.append(
        f"xref distinti: {diagnostica['xref_distinti']:,}"
    )

    righe.append(
        f"File immagine scritti (dopo deduplica per hash): "
        f"{diagnostica['file_scritti']:,}"
    )

    righe.append("")
    righe.append("COERENZA CON IL DATASET")
    righe.append("-" * 60)

    righe.append(
        f"Domande nel dataset: "
        f"{diagnostica['domande_dataset']:,}"
    )

    righe.append(
        f"Domande con figura associata: "
        f"{diagnostica['domande_con_figura']:,}"
    )

    righe.append(
        f"Domande con riferimento testuale a figura: "
        f"{diagnostica['domande_con_riferimento']:,}"
    )

    righe.append("")
    righe.append(
        f"Riferimento testuale MA nessuna figura estratta: "
        f"{diagnostica['riferimento_senza_figura']:,}"
    )

    righe.append(
        f"Figura estratta MA nessun riferimento testuale: "
        f"{diagnostica['figura_senza_riferimento']:,}"
    )

    righe.append("")
    righe.append("FIGURE CONDIVISE FRA PIU' DOMANDE")
    righe.append("-" * 60)

    if not df.empty:

        per_file = df.groupby("file_immagine").size()

        righe.append(
            f"Domande per figura: media "
            f"{per_file.mean():.2f}, "
            f"mediana {per_file.median():.0f}, "
            f"massimo {per_file.max():,}"
        )

    return "\n".join(righe)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Estrae le figure del listato ministeriale "
            "e le associa alle singole domande."
        )
    )

    parser.add_argument(
        "pdf",
        type=Path,
        help="Percorso del PDF ministeriale",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("dataset_patente/dataset_quiz_patente.csv"),
        help="CSV prodotto da estrai_quiz_patente.py",
    )

    parser.add_argument(
        "--immagini",
        type=Path,
        default=Path("immagini"),
        help="Cartella di destinazione delle figure",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset_patente"),
        help="Cartella di output per CSV e report",
    )

    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(f"File non trovato: {args.pdf}")

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"File non trovato: {args.dataset}"
        )

    args.output.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # ESTRAZIONE
    # ========================================================

    print(f"Lettura PDF: {args.pdf}")

    associazioni, diagnostica = estrai(
        args.pdf,
        args.immagini,
    )

    diagnostica["accoppiate"] = len(associazioni)

    # ========================================================
    # UNIONE CON IL DATASET
    # ========================================================

    dataset = pd.read_csv(
        args.dataset,
        encoding="utf-8-sig",
    )

    dataset["riferimento_immagine_testuale"] = (
        dataset["riferimento_immagine_testuale"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes", "vero"])
    )

    unito = dataset.merge(
        associazioni,
        on="id_domanda",
        how="left",
    )

    ha_figura = unito["file_immagine"].notna()
    ha_riferimento = unito["riferimento_immagine_testuale"]

    diagnostica["domande_dataset"] = len(unito)
    diagnostica["domande_con_figura"] = int(ha_figura.sum())
    diagnostica["domande_con_riferimento"] = int(
        ha_riferimento.sum()
    )
    diagnostica["riferimento_senza_figura"] = int(
        (ha_riferimento & ~ha_figura).sum()
    )
    diagnostica["figura_senza_riferimento"] = int(
        (ha_figura & ~ha_riferimento).sum()
    )

    # ========================================================
    # SALVATAGGIO
    # ========================================================

    csv_path = args.output / "dataset_quiz_patente_immagini.csv"

    unito.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
        sep=",",
        quoting=csv.QUOTE_ALL,
        quotechar='"',
        doublequote=True,
        lineterminator="\n",
    )

    report = crea_report(associazioni, diagnostica)

    report_path = args.output / "report_immagini.txt"
    report_path.write_text(report, encoding="utf-8")

    print()
    print(report)
    print()
    print(f"CSV creato: {csv_path.resolve()}")
    print(f"Immagini in: {args.immagini.resolve()}")
    print(f"Report creato: {report_path.resolve()}")


if __name__ == "__main__":
    main()

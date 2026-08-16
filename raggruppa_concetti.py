#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Raggruppamento delle domande in nuclei concettuali.

Le 7.106 domande ministeriali ruotano su un numero molto minore di
concetti reali: la stessa nozione ricorre riformulata, e spesso la
versione VERO e la versione FALSO dello stesso fatto differiscono per
un solo dettaglio. Studiare il nucleo invece della singola frase
riduce il materiale e rende visibile la trappola.

Due tracce, con logiche diverse.

    FIGURATIVA
        Le domande che rimandano a una figura hanno una chiave
        esatta: la figura stessa. L'estrazione (estrai_immagini.py)
        mostra 409 figure distinte per ~3.950 domande, quindi il
        nucleo coincide con la figura. Nessun clustering necessario.

    TESTUALE
        Le domande senza figura vengono raggruppate per similarita'
        lessicale con clustering agglomerativo su TF-IDF di char
        n-gram.

        Sul corpus e' stato confrontato l'uso di embedding semantici
        multilingua: a parita' di numero di nuclei producono una
        purezza di sezione sensibilmente inferiore (84% contro 93%)
        e uniscono concetti distinti che condividono il lessico
        (es. "precedenza a sinistra" con "sorpasso a sinistra").
        Su italiano giuridico formulaico, dove il dettaglio
        discriminante e' una variazione lessicale minima, la
        robustezza semantica degli embedding lavora contro
        l'obiettivo. Restano utili per i rimandi fra nuclei, dove
        invece e' un pregio.

Input:
    dataset_quiz_patente_immagini.csv (da estrai_immagini.py)
    embeddings.npy                    (facoltativo, per i rimandi)

Output:
    nuclei/nuclei_concettuali.csv
    nuclei/domande_per_nucleo.csv
    nuclei/schede_studio.xlsx
    nuclei/report_nuclei.txt

Uso:
    python raggruppa_concetti.py
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances


# ============================================================
# CONFIGURAZIONE
# ============================================================

# Soglia di distanza coseno per il taglio del dendrogramma sulla
# traccia testuale. 0,60 e' il punto in cui i nuclei restano
# mono-sezione al 93% mantenendo circa 1.150 gruppi.
SOGLIA_TESTUALE = 0.60

# Numero di nuclei collegati suggeriti per ciascuna scheda.
RIMANDI_PER_NUCLEO = 3

# Distanza coseno massima (sugli embedding) oltre la quale un
# rimando non viene proposto.
SOGLIA_RIMANDO = 0.45


# ============================================================
# NORMALIZZAZIONE
# ============================================================

def normalizza_testo(testo: str | None) -> str:
    """
    Normalizzazione leggera per il calcolo della similarita'.
    Non viene usata per la visualizzazione: le schede mostrano
    sempre il testo ministeriale originale.
    """

    if testo is None:
        return ""

    testo = unicodedata.normalize("NFKC", str(testo)).lower()

    testo = testo.replace("’", "'").replace("¿", "'")
    testo = testo.replace("'", " ")

    testo = re.sub(r"[^0-9a-zàèéìòù\s]", " ", testo)
    testo = re.sub(r"\s+", " ", testo)

    return testo.strip()


# ============================================================
# CLUSTERING DELLA TRACCIA TESTUALE
# ============================================================

def raggruppa_testuali(
    testi: pd.Series,
    soglia: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Restituisce le etichette di cluster e la matrice di distanza.
    """

    vettorizzatore = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )

    matrice = vettorizzatore.fit_transform(testi)

    distanze = cosine_distances(matrice).astype(np.float32)

    etichette = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=soglia,
        metric="precomputed",
        linkage="average",
    ).fit_predict(distanze)

    return etichette, distanze


def trova_medoide(
    distanze: np.ndarray,
    indici: np.ndarray,
) -> int:
    """
    Indice della domanda piu' centrale del gruppo: quella con
    distanza media minima dalle altre. E' la formulazione che
    rappresenta meglio il nucleo.
    """

    if len(indici) == 1:
        return int(indici[0])

    sotto = distanze[np.ix_(indici, indici)]

    return int(indici[int(sotto.mean(axis=1).argmin())])


# ============================================================
# COSTRUZIONE DEI NUCLEI
# ============================================================

def costruisci_nuclei(
    df: pd.DataFrame,
    distanze_testuali: np.ndarray | None,
) -> pd.DataFrame:
    """
    Una riga per nucleo, con conteggi e domanda rappresentativa.
    """

    nuclei: list[dict] = []

    for id_nucleo, gruppo in df.groupby("id_nucleo", sort=False):

        indici = gruppo.index.to_numpy()

        tipo = gruppo["tipo_nucleo"].iloc[0]

        if tipo == "testuale" and distanze_testuali is not None:

            posizioni = gruppo["posizione_testuale"].to_numpy()

            medoide_pos = trova_medoide(
                distanze_testuali,
                posizioni,
            )

            rappresentativa = gruppo.loc[
                gruppo["posizione_testuale"] == medoide_pos
            ].iloc[0]

        else:
            # Per la traccia figurativa il nucleo e' definito dalla
            # figura: come rappresentativa si prende la domanda
            # piu' corta, di norma la formulazione piu' asciutta.
            rappresentativa = gruppo.loc[
                gruppo["testo"].str.len().idxmin()
            ]

        sezioni = gruppo["sezione"].value_counts()

        n_vero = int((gruppo["risposta"] == "VERO").sum())
        n_falso = int((gruppo["risposta"] == "FALSO").sum())

        nuclei.append({
            "id_nucleo": id_nucleo,
            "tipo": tipo,
            "sezione_prevalente": sezioni.index[0],
            "n_sezioni": int(gruppo["sezione"].nunique()),
            "n_domande": len(gruppo),
            "n_vero": n_vero,
            "n_falso": n_falso,
            "contrasto": n_vero > 0 and n_falso > 0,
            "file_immagine": gruppo["file_immagine"].iloc[0],
            "domanda_rappresentativa": rappresentativa["testo"],
            "risposta_rappresentativa": rappresentativa["risposta"],
        })

    nuclei_df = pd.DataFrame(nuclei)

    return nuclei_df.sort_values(
        ["sezione_prevalente", "n_domande"],
        ascending=[True, False],
    ).reset_index(drop=True)


# ============================================================
# RIMANDI FRA NUCLEI
# ============================================================

def calcola_rimandi(
    df: pd.DataFrame,
    nuclei: pd.DataFrame,
    embeddings: np.ndarray,
) -> pd.Series:
    """
    Per ogni nucleo, i nuclei semanticamente piu' vicini.

    Qui gli embedding lavorano nella direzione giusta: servono a
    dire "questo argomento tocca anche quest'altro", non a decidere
    se due frasi sono lo stesso fatto.
    """

    ordine = nuclei["id_nucleo"].tolist()

    centroidi = np.vstack([
        embeddings[df.index[df["id_nucleo"] == id_nucleo]].mean(axis=0)
        for id_nucleo in ordine
    ])

    norme = np.linalg.norm(centroidi, axis=1, keepdims=True)
    centroidi = centroidi / np.where(norme == 0, 1, norme)

    distanze = cosine_distances(centroidi)
    np.fill_diagonal(distanze, np.inf)

    rimandi: list[str] = []

    for riga in range(len(ordine)):

        vicini = np.argsort(distanze[riga])[:RIMANDI_PER_NUCLEO]

        selezionati = [
            ordine[v]
            for v in vicini
            if distanze[riga, v] <= SOGLIA_RIMANDO
        ]

        rimandi.append(", ".join(selezionati))

    return pd.Series(rimandi, index=nuclei.index)


# ============================================================
# SCHEDE DI STUDIO IN EXCEL
# ============================================================

def scrivi_schede(
    percorso: Path,
    df: pd.DataFrame,
    nuclei: pd.DataFrame,
    cartella_immagini: Path,
) -> None:

    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as ExcelImage
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    blu = Font(bold=True, color="FFFFFF", size=11)
    riempimento_titolo = PatternFill("solid", fgColor="1F3864")
    riempimento_vero = PatternFill("solid", fgColor="E2EFDA")
    riempimento_falso = PatternFill("solid", fgColor="FCE4E4")

    # Giallo: nucleo da verificare a mano (piu' sezioni coinvolte).
    riempimento_dubbio = PatternFill("solid", fgColor="FFF2CC")

    bordo = Border(bottom=Side(style="thin", color="BFBFBF"))

    workbook = Workbook()

    # --------------------------------------------------------
    # INDICE
    # --------------------------------------------------------

    indice = workbook.active
    indice.title = "Indice"

    indice.append([
        "id_nucleo",
        "tipo",
        "sezione",
        "n_domande",
        "VERO",
        "FALSO",
        "contrasto",
        "domanda rappresentativa",
        "rimandi",
    ])

    for cella in indice[1]:
        cella.font = blu
        cella.fill = riempimento_titolo

    for _, riga in nuclei.iterrows():

        indice.append([
            riga["id_nucleo"],
            riga["tipo"],
            riga["sezione_prevalente"],
            riga["n_domande"],
            riga["n_vero"],
            riga["n_falso"],
            "si" if riga["contrasto"] else "no",
            riga["domanda_rappresentativa"],
            riga.get("rimandi", ""),
        ])

        if riga["n_sezioni"] > 1:
            for cella in indice[indice.max_row]:
                cella.fill = riempimento_dubbio

    for colonna, larghezza in zip("ABCDEFGHI", [12, 11, 34, 11, 7, 7, 10, 80, 26]):
        indice.column_dimensions[colonna].width = larghezza

    indice.freeze_panes = "A2"
    indice.auto_filter.ref = f"A1:I{indice.max_row}"

    # --------------------------------------------------------
    # SCHEDE
    # --------------------------------------------------------

    per_nucleo = {
        id_nucleo: gruppo
        for id_nucleo, gruppo in df.groupby("id_nucleo", sort=False)
    }

    for tipo, titolo in [
        ("figurativa", "Schede figure"),
        ("testuale", "Schede testuali"),
    ]:

        foglio = workbook.create_sheet(titolo)

        foglio.column_dimensions["A"].width = 16
        foglio.column_dimensions["B"].width = 10
        foglio.column_dimensions["C"].width = 110

        riga_corrente = 1

        selezione = nuclei[nuclei["tipo"] == tipo]

        for _, nucleo in selezione.iterrows():

            gruppo = per_nucleo[nucleo["id_nucleo"]]

            # Intestazione della scheda
            intestazione = (
                f"{nucleo['id_nucleo']}  —  "
                f"{nucleo['sezione_prevalente']}  —  "
                f"{nucleo['n_domande']} domande "
                f"({nucleo['n_vero']} VERO / {nucleo['n_falso']} FALSO)"
            )

            foglio.cell(riga_corrente, 1, intestazione)
            foglio.merge_cells(
                start_row=riga_corrente,
                start_column=1,
                end_row=riga_corrente,
                end_column=3,
            )

            cella_titolo = foglio.cell(riga_corrente, 1)
            cella_titolo.font = blu
            cella_titolo.fill = (
                riempimento_dubbio
                if nucleo["n_sezioni"] > 1
                else riempimento_titolo
            )

            if nucleo["n_sezioni"] > 1:
                cella_titolo.font = Font(bold=True, size=11)

            riga_inizio_domande = riga_corrente + 1

            # Figura, ancorata alla prima riga della scheda
            if tipo == "figurativa" and isinstance(
                nucleo["file_immagine"], str
            ):

                percorso_figura = (
                    cartella_immagini / nucleo["file_immagine"]
                )

                if percorso_figura.exists():

                    figura = ExcelImage(str(percorso_figura))
                    figura.width = 96
                    figura.height = 96

                    foglio.add_image(
                        figura,
                        f"A{riga_inizio_domande}",
                    )

                    for offset in range(5):
                        foglio.row_dimensions[
                            riga_inizio_domande + offset
                        ].height = 21

            riga_corrente += 1

            # VERO prima, poi FALSO: il contrasto si legge in verticale
            ordinato = gruppo.sort_values(
                ["risposta", "id_domanda"],
                ascending=[False, True],
            )

            for _, domanda in ordinato.iterrows():

                foglio.cell(
                    riga_corrente,
                    2,
                    domanda["risposta"],
                ).fill = (
                    riempimento_vero
                    if domanda["risposta"] == "VERO"
                    else riempimento_falso
                )

                cella_testo = foglio.cell(
                    riga_corrente,
                    3,
                    domanda["testo"],
                )

                cella_testo.alignment = Alignment(
                    vertical="center",
                    wrap_text=False,
                )

                cella_testo.border = bordo

                riga_corrente += 1

            riga_corrente += 1

        foglio.freeze_panes = "A1"

    # --------------------------------------------------------
    # LEGENDA
    # --------------------------------------------------------

    legenda = workbook.create_sheet("Legenda")

    for voce in [
        ("Nucleo concettuale",
         "Insieme di domande che verificano lo stesso fatto."),
        ("Traccia figurativa",
         "Nucleo = figura. Chiave esatta, nessun clustering: "
         "409 figure distinte per circa 3.950 domande."),
        ("Traccia testuale",
         "Nucleo = cluster agglomerativo su TF-IDF char n-gram "
         f"(3-5), distanza coseno media, soglia {SOGLIA_TESTUALE}."),
        ("contrasto = si",
         "Il nucleo contiene sia VERO sia FALSO: la differenza fra "
         "le due formulazioni e' il punto da imparare."),
        ("Celle gialle",
         "Nucleo che copre piu' di una sezione ministeriale: "
         "raggruppamento da verificare a mano."),
        ("rimandi",
         "Nuclei semanticamente vicini, calcolati su embedding "
         "multilingua. Suggerimento di lettura, non gerarchia."),
        ("Fonte",
         "Listato ministeriale AB del 23/04/2025. I testi delle "
         "domande sono riportati senza modifiche."),
    ]:
        legenda.append(list(voce))

    legenda.column_dimensions["A"].width = 26
    legenda.column_dimensions["B"].width = 96

    for riga in legenda.iter_rows():
        riga[0].font = Font(bold=True)
        riga[1].alignment = Alignment(wrap_text=True, vertical="top")

    workbook.save(percorso)


# ============================================================
# REPORT
# ============================================================

def crea_report(
    df: pd.DataFrame,
    nuclei: pd.DataFrame,
) -> str:

    righe: list[str] = []

    righe.append("NUCLEI CONCETTUALI QUIZ PATENTE")
    righe.append("=" * 70)
    righe.append("")

    righe.append(f"Domande: {len(df):,}")
    righe.append(f"Nuclei: {len(nuclei):,}")

    righe.append(
        f"Fattore di compressione: "
        f"{len(df) / len(nuclei):.2f}x"
    )

    righe.append("")
    righe.append("PER TRACCIA")
    righe.append("-" * 70)

    for tipo in ["figurativa", "testuale"]:

        sel = nuclei[nuclei["tipo"] == tipo]
        dom = df[df["tipo_nucleo"] == tipo]

        if sel.empty:
            continue

        righe.append(
            f"{tipo:12s} "
            f"domande {len(dom):5,}  "
            f"nuclei {len(sel):5,}  "
            f"compressione {len(dom) / len(sel):5.2f}x  "
            f"mediana {sel['n_domande'].median():.0f} domande/nucleo"
        )

    righe.append("")
    righe.append("QUALITA' DEL RAGGRUPPAMENTO")
    righe.append("-" * 70)

    mono = int((nuclei["n_sezioni"] == 1).sum())

    righe.append(
        f"Nuclei su una sola sezione ministeriale: "
        f"{mono:,} / {len(nuclei):,} "
        f"({mono / len(nuclei) * 100:.1f}%)"
    )

    righe.append(
        f"Nuclei su piu' sezioni (evidenziati in giallo): "
        f"{len(nuclei) - mono:,}"
    )

    singoletti = int((nuclei["n_domande"] == 1).sum())

    righe.append(
        f"Nuclei con una sola domanda: "
        f"{singoletti:,} "
        f"({singoletti / len(nuclei) * 100:.1f}%)"
    )

    contrasto = int(nuclei["contrasto"].sum())

    righe.append(
        f"Nuclei con VERO e FALSO a confronto: "
        f"{contrasto:,} "
        f"({contrasto / len(nuclei) * 100:.1f}%)"
    )

    righe.append("")
    righe.append("NUCLEI PIU' DENSI")
    righe.append("-" * 70)

    for _, riga in nuclei.nlargest(12, "n_domande").iterrows():

        righe.append(
            f"{riga['id_nucleo']:>10s}  "
            f"{riga['n_domande']:3d} dom.  "
            f"{riga['sezione_prevalente'][:44]:44s}  "
            f"{riga['domanda_rappresentativa'][:60]}"
        )

    righe.append("")
    righe.append("CARICO DI STUDIO PER SEZIONE")
    righe.append("-" * 70)

    per_sezione = (
        nuclei
        .groupby("sezione_prevalente")
        .agg(nuclei=("id_nucleo", "size"),
             domande=("n_domande", "sum"))
        .sort_values("nuclei", ascending=False)
    )

    for sezione, riga in per_sezione.iterrows():

        righe.append(
            f"{riga['nuclei']:5d} nuclei  "
            f"({riga['domande']:5d} dom.)  "
            f"{sezione[:70]}"
        )

    return "\n".join(righe)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Raggruppa le domande dei quiz patente "
            "in nuclei concettuali."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "dataset_patente/dataset_quiz_patente_immagini.csv"
        ),
        help="CSV prodotto da estrai_immagini.py",
    )

    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("embeddings.npy"),
        help="Embedding delle domande, per i rimandi fra nuclei",
    )

    parser.add_argument(
        "--immagini",
        type=Path,
        default=Path("immagini"),
        help="Cartella delle figure estratte",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("nuclei"),
        help="Cartella di output (default: nuclei)",
    )

    parser.add_argument(
        "--soglia",
        type=float,
        default=SOGLIA_TESTUALE,
        help=(
            "Soglia di distanza coseno per la traccia testuale "
            f"(default: {SOGLIA_TESTUALE})"
        ),
    )

    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"File non trovato: {args.dataset}. "
            "Eseguire prima estrai_immagini.py."
        )

    args.output.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # LETTURA
    # ========================================================

    print(f"Lettura dataset: {args.dataset}")

    df = pd.read_csv(args.dataset, encoding="utf-8-sig")

    df = df[df["risposta"].isin(["VERO", "FALSO"])].copy()
    df = df.reset_index(drop=True)

    ha_figura = df["file_immagine"].notna()

    df["tipo_nucleo"] = np.where(ha_figura, "figurativa", "testuale")

    # ========================================================
    # TRACCIA FIGURATIVA
    # ========================================================

    print("Traccia figurativa: nucleo = figura...")

    codici_figura = {
        nome: f"FIG-{indice + 1:04d}"
        for indice, nome in enumerate(
            sorted(df.loc[ha_figura, "file_immagine"].unique())
        )
    }

    df.loc[ha_figura, "id_nucleo"] = (
        df.loc[ha_figura, "file_immagine"].map(codici_figura)
    )

    # ========================================================
    # TRACCIA TESTUALE
    # ========================================================

    print(
        f"Traccia testuale: clustering char n-gram "
        f"(soglia {args.soglia})..."
    )

    testuali = df.loc[~ha_figura].copy()

    testuali["posizione_testuale"] = np.arange(len(testuali))

    etichette, distanze = raggruppa_testuali(
        testuali["testo"].map(normalizza_testo),
        args.soglia,
    )

    # Rinumerazione stabile per dimensione decrescente
    conteggi = pd.Series(etichette).value_counts()

    rinumera = {
        vecchia: f"TXT-{indice + 1:04d}"
        for indice, vecchia in enumerate(conteggi.index)
    }

    df.loc[~ha_figura, "id_nucleo"] = [
        rinumera[e] for e in etichette
    ]

    df.loc[~ha_figura, "posizione_testuale"] = (
        testuali["posizione_testuale"].to_numpy()
    )

    df["posizione_testuale"] = (
        df["posizione_testuale"].astype("Int64")
    )

    # ========================================================
    # NUCLEI
    # ========================================================

    print("Costruzione dei nuclei...")

    nuclei = costruisci_nuclei(df, distanze)

    # ========================================================
    # RIMANDI
    # ========================================================

    if args.embeddings.exists():

        print("Calcolo dei rimandi fra nuclei...")

        embeddings = np.load(args.embeddings)

        if len(embeddings) == len(df):
            nuclei["rimandi"] = calcola_rimandi(
                df, nuclei, embeddings
            )

        else:
            print(
                f"  Embedding ignorati: {len(embeddings)} righe "
                f"contro {len(df)} domande."
            )
            nuclei["rimandi"] = ""

    else:
        print("  embeddings.npy assente: rimandi non calcolati.")
        nuclei["rimandi"] = ""

    # ========================================================
    # SALVATAGGIO
    # ========================================================

    print("Salvataggio...")

    opzioni_csv = dict(
        index=False,
        encoding="utf-8-sig",
        sep=",",
        quoting=csv.QUOTE_ALL,
        quotechar='"',
        doublequote=True,
        lineterminator="\n",
    )

    nuclei.to_csv(
        args.output / "nuclei_concettuali.csv",
        **opzioni_csv,
    )

    colonne = [
        "id_nucleo",
        "tipo_nucleo",
        "id_domanda",
        "id_quesito",
        "sezione",
        "testo",
        "risposta",
        "file_immagine",
    ]

    (
        df[colonne]
        .sort_values(["id_nucleo", "risposta", "id_domanda"],
                     ascending=[True, False, True])
        .to_csv(
            args.output / "domande_per_nucleo.csv",
            **opzioni_csv,
        )
    )

    print("Generazione schede Excel...")

    scrivi_schede(
        args.output / "schede_studio.xlsx",
        df,
        nuclei,
        args.immagini,
    )

    report = crea_report(df, nuclei)

    (args.output / "report_nuclei.txt").write_text(
        report,
        encoding="utf-8",
    )

    print()
    print(report)
    print()
    print(f"Risultati in: {args.output.resolve()}")


if __name__ == "__main__":
    main()

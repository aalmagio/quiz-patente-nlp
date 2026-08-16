#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Estrazione strutturata del listato ministeriale quiz patente AB.

Input:
    PDF ministeriale

Output:
    dataset_quiz_patente.csv
    dataset_quiz_patente.parquet       (se pyarrow è installato)
    anomalie_estrazione.csv
    report_estrazione.txt

Campi del dataset:
    id_domanda
    id_quesito
    sezione
    testo
    risposta
    pagina
    riferimento_immagine_testuale

Uso:
    python estrai_quiz_patente.py "domande AB italiano 23 04 2025.pdf"

oppure:

    python estrai_quiz_patente.py input.pdf --output ./dataset_patente
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

import pandas as pd
import pymupdf


# ============================================================
# REGEX
# ============================================================

# Esempio:
# Quesito n° 4328 - Segnali di indicazione
RE_QUESITO = re.compile(
    r"^\s*Quesito\s+n[°º]\s*(\d+)\s*-\s*(.*)\s*$",
    re.IGNORECASE,
)


# Le domande ministeriali iniziano con ID a 5 cifre:
#
# 21810 Il segnale raffigurato...
# 18351 Le strade extraurbane...
RE_DOMANDA = re.compile(
    r"^\s*(\d{5})\s+(.*)$"
)


# Con get_text("text", sort=True) la risposta è normalmente
# alla fine della prima riga della domanda:
#
# 18351 Le strade ... separate        VERO
RE_RISPOSTA_FINE = re.compile(
    r"\s+(VERO|FALSO)\s*$",
    re.IGNORECASE,
)


# Fallback per eventuali PDF nei quali VERO/FALSO
# venga restituito su una riga autonoma.
RE_SOLO_RISPOSTA = re.compile(
    r"^\s*(VERO|FALSO)\s*$",
    re.IGNORECASE,
)


# Indicatore puramente testuale:
# NON analizziamo l'immagine.
#
# Serve solo per sapere se la domanda contiene formule come:
# "il segnale raffigurato"
# "in figura"
# ecc.
RE_RIFERIMENTO_IMMAGINE = re.compile(
    r"\b("
    r"raffigurat[oaie]"
    r"|in\s+figura"
    r"|figura\s+[A-Z]"
    r"|rappresentat[oaie]\s+(?:in|nel|nella)\s+(?:figura|segnale)"
    r"|segnale\s+in\s+figura"
    r"|pannello\s+in\s+figura"
    r")\b",
    re.IGNORECASE,
)


# ============================================================
# NORMALIZZAZIONE TESTO
# ============================================================

def normalizza_testo(testo: str | None) -> str:
    """
    Normalizza il testo estratto dal PDF senza alterarne
    sostanzialmente il contenuto.

    - normalizzazione Unicode
    - rimozione soft-hyphen
    - normalizzazione spazi
    - correzione del carattere ¿ usato nel PDF al posto
      dell'apostrofo in alcuni punti (es. dell¿ambiente)
    """

    if not testo:
        return ""

    testo = unicodedata.normalize(
        "NFKC",
        testo
    )

    # Non-breaking space
    testo = testo.replace(
        "\xa0",
        " "
    )

    # Soft hyphen
    testo = testo.replace(
        "\u00ad",
        ""
    )

    # Nel PDF compare, per esempio:
    # dell¿ambiente
    testo = testo.replace(
        "¿",
        "'"
    )

    # Newline / tab / spazi multipli
    testo = re.sub(
        r"\s+",
        " ",
        testo
    )

    return testo.strip()


# ============================================================
# RICONOSCIMENTO DELLE INTESTAZIONI DELLA TABELLA
# ============================================================

def e_intestazione_pdf(linea: str) -> bool:
    """
    Identifica righe del PDF che non fanno parte
    né della sezione né della domanda.

    Esempi:
        Ministero delle Infrastrutture...
        Numero Testo domanda Risposta Corretta Immagine
        domanda
    """

    testo = normalizza_testo(
        linea
    ).lower()

    if not testo:
        return True

    if testo.startswith(
        "ministero delle infrastrutture e dei trasporti"
    ):
        return True

    if testo == "domanda":
        return True

    if (
        "testo domanda" in testo
        and "risposta corretta" in testo
    ):
        return True

    if testo.startswith("numero") and (
        "testo domanda" in testo
        or testo == "numero"
    ):
        return True

    return False


# ============================================================
# ESTRAZIONE DEL DATASET
# ============================================================

def estrai_dataset(
    pdf_path: Path
) -> tuple[pd.DataFrame, set[int]]:

    documento = pymupdf.open(
        pdf_path
    )

    righe: list[dict] = []

    # Tutti gli ID che incontriamo nel testo PDF.
    # Li useremo successivamente per controllare che
    # nessuna domanda sia stata persa.
    id_visti_nel_pdf: set[int] = set()

    # Stato corrente.
    #
    # È fondamentale mantenerlo anche passando
    # da una pagina alla successiva perché un quesito
    # può continuare nella pagina seguente.
    quesito_corrente: int | None = None
    sezione_corrente: str | None = None

    # Diventa True quando abbiamo letto:
    #
    # Quesito n° XXXX - ...
    #
    # e dobbiamo raccogliere eventuali righe successive
    # che completano il titolo della sezione.
    raccogli_sezione = False

    # Domanda attualmente in costruzione.
    domanda_corrente: dict | None = None


    # ========================================================
    # FUNZIONE INTERNA:
    # CHIUDE LA DOMANDA ATTUALE
    # ========================================================

    def chiudi_domanda() -> None:

        nonlocal domanda_corrente

        if domanda_corrente is None:
            return

        domanda_corrente[
            "testo"
        ] = normalizza_testo(
            domanda_corrente["testo"]
        )

        domanda_corrente[
            "sezione"
        ] = normalizza_testo(
            domanda_corrente["sezione"]
        )

        # Calcoliamo l'indicatore di riferimento
        # testuale a immagine/figura.
        domanda_corrente[
            "riferimento_immagine_testuale"
        ] = bool(
            RE_RIFERIMENTO_IMMAGINE.search(
                domanda_corrente["testo"]
            )
        )

        righe.append(
            domanda_corrente
        )

        domanda_corrente = None


    # ========================================================
    # LETTURA DEL PDF
    # ========================================================

    for numero_pagina, pagina in enumerate(
        documento,
        start=1
    ):

        # ----------------------------------------------------
        # DIFFERENZA FONDAMENTALE RISPETTO ALLA VERSIONE
        # PRECEDENTE
        #
        # NON usiamo più:
        #
        #     get_text("blocks")
        #
        # Usiamo invece il testo ordinato secondo
        # l'ordine visuale della pagina.
        # ----------------------------------------------------

        testo_pagina = pagina.get_text(
            "text",
            sort=True
        )

        for riga_originale in testo_pagina.splitlines():

            riga = normalizza_testo(
                riga_originale
            )

            if not riga:
                continue


            # =================================================
            # 1. NUOVO QUESITO
            # =================================================

            match_quesito = RE_QUESITO.match(
                riga
            )

            if match_quesito:

                # Se stavamo costruendo una domanda precedente,
                # la chiudiamo.
                chiudi_domanda()

                quesito_corrente = int(
                    match_quesito.group(1)
                )

                sezione_corrente = normalizza_testo(
                    match_quesito.group(2)
                )

                # Il titolo della sezione potrebbe continuare
                # nelle righe successive.
                raccogli_sezione = True

                continue


            # =================================================
            # 2. NUOVA DOMANDA
            # =================================================

            match_domanda = RE_DOMANDA.match(
                riga
            )

            if match_domanda:

                # Chiudiamo la domanda precedente.
                chiudi_domanda()

                raccogli_sezione = False

                id_domanda = int(
                    match_domanda.group(1)
                )

                id_visti_nel_pdf.add(
                    id_domanda
                )

                resto = normalizza_testo(
                    match_domanda.group(2)
                )


                # =============================================
                # CERCA VERO/FALSO ALLA FINE DELLA RIGA
                # =============================================

                match_risposta = (
                    RE_RISPOSTA_FINE.search(
                        resto
                    )
                )

                if match_risposta:

                    risposta = (
                        match_risposta
                        .group(1)
                        .upper()
                    )

                    # Tutto quello prima di VERO/FALSO
                    # è testo della domanda.
                    testo_domanda = normalizza_testo(
                        resto[
                            :match_risposta.start()
                        ]
                    )

                else:

                    # Fallback.
                    #
                    # Nel PDF attuale non dovrebbe accadere,
                    # ma lasciamo comunque la gestione.
                    risposta = None
                    testo_domanda = resto


                domanda_corrente = {

                    "id_domanda":
                        id_domanda,

                    "id_quesito":
                        quesito_corrente,

                    "sezione":
                        sezione_corrente,

                    "testo":
                        testo_domanda,

                    "risposta":
                        risposta,

                    # Pagina dove INIZIA la domanda
                    "pagina":
                        numero_pagina,

                    "riferimento_immagine_testuale":
                        False,
                }

                continue


            # =================================================
            # 3. INTESTAZIONI PDF
            # =================================================

            if e_intestazione_pdf(
                riga
            ):

                # L'intestazione della tabella indica anche
                # che abbiamo finito di raccogliere il titolo
                # della sezione.
                raccogli_sezione = False

                continue


            # =================================================
            # 4. CONTINUAZIONE DEL TITOLO DELLA SEZIONE
            # =================================================

            if (
                raccogli_sezione
                and domanda_corrente is None
            ):

                sezione_corrente = normalizza_testo(
                    f"{sezione_corrente or ''} {riga}"
                )

                continue


            # =================================================
            # 5. CONTINUAZIONE DEL TESTO DELLA DOMANDA
            # =================================================

            if domanda_corrente is not None:

                # ---------------------------------------------
                # Caso:
                #
                # VERO
                #
                # o
                #
                # FALSO
                #
                # su una riga autonoma.
                # ---------------------------------------------

                match_solo_risposta = (
                    RE_SOLO_RISPOSTA.match(
                        riga
                    )
                )

                if (
                    domanda_corrente["risposta"]
                    is None
                    and match_solo_risposta
                ):

                    domanda_corrente[
                        "risposta"
                    ] = (
                        match_solo_risposta
                        .group(1)
                        .upper()
                    )

                    continue


                # ---------------------------------------------
                # Ulteriore fallback:
                #
                # una continuazione potrebbe teoricamente
                # terminare con VERO/FALSO.
                # ---------------------------------------------

                if (
                    domanda_corrente["risposta"]
                    is None
                ):

                    match_risposta = (
                        RE_RISPOSTA_FINE.search(
                            riga
                        )
                    )

                    if match_risposta:

                        domanda_corrente[
                            "risposta"
                        ] = (
                            match_risposta
                            .group(1)
                            .upper()
                        )

                        riga = normalizza_testo(
                            riga[
                                :match_risposta.start()
                            ]
                        )


                # ---------------------------------------------
                # AGGIUNGE LA CONTINUAZIONE DELLA DOMANDA
                # ---------------------------------------------

                if riga:

                    domanda_corrente[
                        "testo"
                    ] = normalizza_testo(
                        f"{domanda_corrente['testo']} {riga}"
                    )


    # ========================================================
    # FINE DOCUMENTO
    # ========================================================

    chiudi_domanda()

    documento.close()


    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        righe
    )


    if not df.empty:

        df[
            "id_domanda"
        ] = df[
            "id_domanda"
        ].astype(
            "Int64"
        )

        df[
            "id_quesito"
        ] = df[
            "id_quesito"
        ].astype(
            "Int64"
        )

        df[
            "pagina"
        ] = df[
            "pagina"
        ].astype(
            "Int64"
        )

        df[
            "riferimento_immagine_testuale"
        ] = (
            df[
                "riferimento_immagine_testuale"
            ]
            .astype(bool)
        )


    return (
        df,
        id_visti_nel_pdf
    )


# ============================================================
# CONTROLLO DI ID FINITI PER ERRORE DENTRO IL TESTO
# ============================================================

def trova_id_intrusi(
    df: pd.DataFrame,
    id_validi: set[int],
) -> pd.DataFrame:

    """
    Cerca nel testo delle domande numeri di 5 cifre
    corrispondenti a ID reali di altre domande.

    Se il parser funzionasse male come nella versione
    precedente, potremmo trovare qualcosa del tipo:

        18351 testo domanda
        18352 testo domanda
        18353 testo domanda

    tutto dentro la stessa cella.

    Questo controllo dovrebbe quindi restituire zero righe.
    """

    if df.empty:
        return df.copy()


    pattern = re.compile(
        r"(?<!\d)(\d{5})(?!\d)"
    )


    def trova(
        testo: str
    ) -> str:

        trovati = {

            int(x)

            for x in pattern.findall(
                str(testo)
            )

            if int(x) in id_validi
        }

        return ",".join(
            str(x)
            for x in sorted(trovati)
        )


    controllo = df.copy()

    controllo[
        "id_intrusi_nel_testo"
    ] = (
        controllo[
            "testo"
        ]
        .fillna("")
        .apply(trova)
    )


    return controllo[
        controllo[
            "id_intrusi_nel_testo"
        ] != ""
    ].copy()


# ============================================================
# COSTRUZIONE FILE ANOMALIE
# ============================================================

def costruisci_anomalie(
    df: pd.DataFrame,
    id_visti_nel_pdf: set[int],
) -> pd.DataFrame:

    anomalie: list[pd.DataFrame] = []


    def aggiungi(
        mask,
        problema: str
    ) -> None:

        subset = df.loc[
            mask
        ].copy()

        if subset.empty:
            return

        subset.insert(
            0,
            "problema",
            problema
        )

        anomalie.append(
            subset
        )


    # --------------------------------------------------------
    # ID DUPLICATI
    # --------------------------------------------------------

    aggiungi(

        df[
            "id_domanda"
        ].duplicated(
            keep=False
        ),

        "ID domanda duplicato"
    )


    # --------------------------------------------------------
    # RISPOSTA MANCANTE
    # --------------------------------------------------------

    aggiungi(

        df[
            "risposta"
        ].isna(),

        "Risposta mancante"
    )


    # --------------------------------------------------------
    # RISPOSTA NON VALIDA
    # --------------------------------------------------------

    aggiungi(

        ~df[
            "risposta"
        ].isin(
            [
                "VERO",
                "FALSO"
            ]
        ),

        "Risposta non valida"
    )


    # --------------------------------------------------------
    # ID QUESITO MANCANTE
    # --------------------------------------------------------

    aggiungi(

        df[
            "id_quesito"
        ].isna(),

        "ID quesito mancante"
    )


    # --------------------------------------------------------
    # SEZIONE MANCANTE
    # --------------------------------------------------------

    aggiungi(

        df[
            "sezione"
        ].isna()
        |
        (
            df[
                "sezione"
            ]
            .fillna("")
            .str.strip()
            == ""
        ),

        "Sezione mancante"
    )


    # --------------------------------------------------------
    # TESTO VUOTO
    # --------------------------------------------------------

    aggiungi(

        df[
            "testo"
        ].isna()
        |
        (
            df[
                "testo"
            ]
            .fillna("")
            .str.strip()
            == ""
        ),

        "Testo domanda vuoto"
    )


    # --------------------------------------------------------
    # POSSIBILI ID DI ALTRE DOMANDE NEL TESTO
    # --------------------------------------------------------

    intrusi = trova_id_intrusi(
        df,
        id_visti_nel_pdf
    )

    if not intrusi.empty:

        intrusi.insert(

            0,

            "problema",

            "Possibile ID di altra domanda dentro il testo"
        )

        anomalie.append(
            intrusi
        )


    # --------------------------------------------------------
    # ID VISTI NEL PDF MA NON FINITI NEL DATASET
    # --------------------------------------------------------

    id_estratti = set(

        df[
            "id_domanda"
        ]
        .dropna()
        .astype(int)
        .tolist()
    )


    id_mancanti = sorted(

        id_visti_nel_pdf
        -
        id_estratti
    )


    if id_mancanti:

        anomalie.append(

            pd.DataFrame({

                "problema": [

                    "ID visto nel PDF ma non estratto"

                ] * len(
                    id_mancanti
                ),

                "id_domanda":
                    id_mancanti,
            })
        )


    # --------------------------------------------------------
    # NESSUNA ANOMALIA
    # --------------------------------------------------------

    if not anomalie:

        return pd.DataFrame(

            columns=[

                "problema",
                "id_domanda",
                "id_quesito",
                "sezione",
                "testo",
                "risposta",
                "pagina",
                "riferimento_immagine_testuale",
            ]
        )


    return pd.concat(

        anomalie,

        ignore_index=True,

        sort=False
    )


# ============================================================
# REPORT
# ============================================================

def crea_report(
    df: pd.DataFrame,
    id_visti_nel_pdf: set[int],
    anomalie: pd.DataFrame,
) -> str:

    righe: list[str] = []


    righe.append(
        "REPORT ESTRAZIONE QUIZ PATENTE"
    )

    righe.append(
        "=" * 60
    )

    righe.append("")


    # --------------------------------------------------------
    # DIMENSIONI
    # --------------------------------------------------------

    righe.append(
        f"Numero domande: "
        f"{len(df):,}"
    )

    righe.append(
        f"ID domanda univoci: "
        f"{df['id_domanda'].nunique():,}"
    )

    righe.append(
        f"ID domanda individuati nel testo PDF: "
        f"{len(id_visti_nel_pdf):,}"
    )

    righe.append(
        f"Numero quesiti: "
        f"{df['id_quesito'].nunique():,}"
    )

    righe.append(
        f"Numero sezioni: "
        f"{df['sezione'].nunique():,}"
    )


    # --------------------------------------------------------
    # DISTRIBUZIONE RISPOSTE
    # --------------------------------------------------------

    righe.append("")

    righe.append(
        "DISTRIBUZIONE RISPOSTE"
    )

    righe.append(
        "-" * 60
    )


    for risposta in [
        "VERO",
        "FALSO"
    ]:

        numero = int(
            (
                df[
                    "risposta"
                ]
                == risposta
            ).sum()
        )

        percentuale = (

            numero
            / len(df)
            * 100

            if len(df)

            else 0
        )

        righe.append(

            f"{risposta}: "
            f"{numero:,} "
            f"({percentuale:.2f}%)"
        )


    senza_risposta = int(
        df[
            "risposta"
        ].isna().sum()
    )

    righe.append(
        f"SENZA RISPOSTA: "
        f"{senza_risposta:,}"
    )


    # --------------------------------------------------------
    # RIFERIMENTI TESTUALI A FIGURA
    # --------------------------------------------------------

    righe.append("")

    righe.append(
        "DOMANDE CON RIFERIMENTO TESTUALE A FIGURA/SEGNALE"
    )

    righe.append(
        "-" * 60
    )


    n_immagine = int(

        df[
            "riferimento_immagine_testuale"
        ].sum()
    )


    percentuale_immagine = (

        n_immagine
        / len(df)
        * 100

        if len(df)

        else 0
    )


    righe.append(

        f"{n_immagine:,} "
        f"/ "
        f"{len(df):,} "
        f"({percentuale_immagine:.2f}%)"
    )


    # --------------------------------------------------------
    # SEZIONI
    # --------------------------------------------------------

    righe.append("")

    righe.append(
        "SEZIONI"
    )

    righe.append(
        "-" * 60
    )


    sezioni = (

        df
        .groupby(
            "sezione",
            dropna=False
        )
        .size()
        .sort_values(
            ascending=False
        )
    )


    for sezione, numero in sezioni.items():

        righe.append(

            f"{numero:5d}  "
            f"{sezione}"
        )


    # --------------------------------------------------------
    # VALIDAZIONE
    # --------------------------------------------------------

    righe.append("")

    righe.append(
        "VALIDAZIONE"
    )

    righe.append(
        "-" * 60
    )


    duplicati = int(

        df[
            "id_domanda"
        ]
        .duplicated(
            keep=False
        )
        .sum()
    )


    id_estratti = set(

        df[
            "id_domanda"
        ]
        .dropna()
        .astype(int)
        .tolist()
    )


    id_mancanti = (

        id_visti_nel_pdf
        -
        id_estratti
    )


    intrusi = trova_id_intrusi(

        df,

        id_visti_nel_pdf
    )


    righe.append(

        f"ID duplicati: "
        f"{duplicati:,}"
    )


    righe.append(

        f"ID visti nel PDF ma non estratti: "
        f"{len(id_mancanti):,}"
    )


    righe.append(

        f"Domande senza risposta: "
        f"{df['risposta'].isna().sum():,}"
    )


    righe.append(

        f"Domande senza id_quesito: "
        f"{df['id_quesito'].isna().sum():,}"
    )


    righe.append(

        f"Domande senza sezione: "
        f"{(df['sezione'].fillna('').str.strip() == '').sum():,}"
    )


    righe.append(

        f"Testi vuoti: "
        f"{(df['testo'].fillna('').str.strip() == '').sum():,}"
    )


    righe.append(

        f"Testi con possibile ID di altra domanda: "
        f"{len(intrusi):,}"
    )


    # --------------------------------------------------------
    # ESITO
    # --------------------------------------------------------

    if anomalie.empty:

        righe.append("")

        righe.append(
            "OK: nessuna anomalia strutturale rilevata."
        )

    else:

        righe.append("")

        righe.append(

            f"ATTENZIONE: "
            f"{len(anomalie):,} "
            f"segnalazioni scritte in "
            f"anomalie_estrazione.csv."
        )


    return "\n".join(
        righe
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(

        description=(

            "Estrae dal PDF ministeriale "
            "il dataset strutturato "
            "dei quiz patente AB."
        )
    )


    parser.add_argument(

        "pdf",

        type=Path,

        help=(
            "Percorso del PDF ministeriale"
        )
    )


    parser.add_argument(

        "--output",

        type=Path,

        default=Path(
            "dataset_patente"
        ),

        help=(

            "Cartella di output "
            "(default: dataset_patente)"
        )
    )


    args = parser.parse_args()


    pdf_path: Path = args.pdf
    output_dir: Path = args.output


    # ========================================================
    # CONTROLLO FILE
    # ========================================================

    if not pdf_path.exists():

        raise FileNotFoundError(

            f"File non trovato: "
            f"{pdf_path}"
        )


    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )


    print(
        f"Lettura PDF: "
        f"{pdf_path}"
    )


    # ========================================================
    # ESTRAZIONE
    # ========================================================

    df, id_visti_nel_pdf = estrai_dataset(
        pdf_path
    )


    # ========================================================
    # VALIDAZIONE
    # ========================================================

    anomalie = costruisci_anomalie(

        df,

        id_visti_nel_pdf
    )


    # ========================================================
    # CSV PRINCIPALE
    # ========================================================

    csv_path = (

        output_dir
        /
        "dataset_quiz_patente.csv"
    )


    # QUOTE_ALL:
    #
    # tutte le colonne vengono racchiuse tra doppi apici.
    #
    # In questo modo virgole e altri caratteri presenti
    # nel testo delle domande non possono alterare
    # la struttura del CSV.

    df.to_csv(

        csv_path,

        index=False,

        encoding="utf-8-sig",

        sep=",",

        quoting=csv.QUOTE_ALL,

        quotechar='"',

        doublequote=True,

        lineterminator="\n"
    )


    # ========================================================
    # CSV ANOMALIE
    # ========================================================

    anomalie_path = (

        output_dir
        /
        "anomalie_estrazione.csv"
    )


    anomalie.to_csv(

        anomalie_path,

        index=False,

        encoding="utf-8-sig",

        sep=",",

        quoting=csv.QUOTE_ALL,

        quotechar='"',

        doublequote=True,

        lineterminator="\n"
    )


    # ========================================================
    # PARQUET
    # ========================================================

    parquet_path = (

        output_dir
        /
        "dataset_quiz_patente.parquet"
    )


    parquet_creato = False


    try:

        df.to_parquet(

            parquet_path,

            index=False
        )

        parquet_creato = True


    except (
        ImportError,
        ModuleNotFoundError
    ):

        pass


    # ========================================================
    # REPORT
    # ========================================================

    report = crea_report(

        df,

        id_visti_nel_pdf,

        anomalie
    )


    report_path = (

        output_dir
        /
        "report_estrazione.txt"
    )


    report_path.write_text(

        report,

        encoding="utf-8"
    )


    # ========================================================
    # OUTPUT CONSOLE
    # ========================================================

    print()

    print(
        report
    )

    print()


    print(

        f"CSV creato: "
        f"{csv_path.resolve()}"
    )


    print(

        f"Anomalie: "
        f"{anomalie_path.resolve()}"
    )


    if parquet_creato:

        print(

            f"Parquet creato: "
            f"{parquet_path.resolve()}"
        )

    else:

        print(

            "Parquet non creato: "
            "installare pyarrow con "
            "'pip install pyarrow'."
        )


    print(

        f"Report creato: "
        f"{report_path.resolve()}"
    )


# ============================================================
# AVVIO
# ============================================================

if __name__ == "__main__":

    main()
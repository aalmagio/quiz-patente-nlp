#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calcolo degli embedding semantici delle domande.

Passaggio facoltativo della pipeline. Gli embedding NON vengono usati
per costruire i nuclei concettuali: sul corpus ministeriale danno un
raggruppamento peggiore dei char n-gram, perche' sono robusti proprio
alle variazioni lessicali minime che qui distinguono il VERO dal FALSO.

Servono solo a raggruppa_concetti.py per calcolare i rimandi fra
nuclei ("questo argomento tocca anche quest'altro"), dove la
robustezza semantica e' invece un pregio.

Se embeddings.npy non esiste, raggruppa_concetti.py funziona lo stesso
e produce le schede senza la colonna rimandi.

Input:
    dataset_quiz_patente_immagini.csv

Output:
    embeddings.npy   (float32, una riga per domanda, L2-normalizzato)

Requisiti:
    pip install sentence-transformers

Uso:
    python calcola_embeddings.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELLO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Calcola gli embedding semantici delle domande "
            "per i rimandi fra nuclei."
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
        "--output",
        type=Path,
        default=Path("embeddings.npy"),
        help="File di destinazione (default: embeddings.npy)",
    )

    parser.add_argument(
        "--modello",
        default=MODELLO,
        help=f"Modello sentence-transformers (default: {MODELLO})",
    )

    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"File non trovato: {args.dataset}. "
            "Eseguire prima estrai_immagini.py."
        )

    try:
        from sentence_transformers import SentenceTransformer

    except ImportError as errore:
        raise SystemExit(
            "sentence-transformers non installato.\n"
            "Installare con: pip install sentence-transformers\n"
            "Oppure saltare questo passaggio: raggruppa_concetti.py "
            "funziona anche senza embeddings.npy."
        ) from errore

    df = pd.read_csv(args.dataset, encoding="utf-8-sig")

    df = df[df["risposta"].isin(["VERO", "FALSO"])].copy()

    print(f"Domande: {len(df):,}")
    print(f"Modello: {args.modello}")
    print("Primo avvio: il modello viene scaricato (~470 MB).")

    modello = SentenceTransformer(args.modello)

    embeddings = modello.encode(
        df["testo"].tolist(),
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.save(args.output, embeddings)

    print()
    print(f"Embedding salvati: {args.output.resolve()}")
    print(f"Dimensioni: {embeddings.shape}")


if __name__ == "__main__":
    main()

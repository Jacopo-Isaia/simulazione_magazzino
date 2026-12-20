"""
Analisi dei dati REALI di assenza (da usare quando l'ufficio paghe fornisce i dati).

Formato atteso del CSV (una riga per giorno lavorativo):

    data,organico,assenti_ferie,assenti_malattia
    2026-01-02,23,2,1
    ...

Esegue:
1. stima della probabilità di assenza imprevista p con IC 95% a blocchi mensili
   (le giornate non sono indipendenti; Wilson è riportato solo per confronto);
2. test chi-quadro di omogeneità: la quota di assenze per malattia è la
   stessa in tutti i mesi? (H0: nessuna stagionalità);
3. test di sovradispersione: il numero di malati al giorno segue una
   binomiale Bin(organico, p)? (indice di dispersione e test chi-quadro
   sull'indice: sotto H0, (N-1)*D ~ chi2(N-1) con D = S^2 / (n p (1-p)));
4. stampa il valore da inserire in magazzino/parametri.py (P_IMPREVISTI).

Uso:  python analisi_dati_reali.py assenze.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from magazzino.analitico import wilson


def analizza(percorso):
    df = pd.read_csv(percorso, parse_dates=["data"])
    org = df["organico"].to_numpy()
    fer = df["assenti_ferie"].to_numpy()
    mal = df["assenti_malattia"].to_numpy()
    esposti = org - fer                     # chi poteva ammalarsi (non in ferie)

    # 1. stima di p
    # Le giornate-persona NON sono indipendenti (una malattia dura più giorni,
    # l'influenza colpisce più persone insieme): l'IC di Wilson sulle giornate
    # sarebbe troppo stretto. Si usa un IC "a blocchi" per mese di calendario
    # (stimatore del rapporto con errore standard robusto per cluster).
    k, n = mal.sum(), esposti.sum()
    p = k / n
    blocco = df["data"].dt.to_period("M")
    km = pd.Series(mal).groupby(blocco.values).sum().to_numpy()
    nm = pd.Series(esposti).groupby(blocco.values).sum().to_numpy()
    M = len(km)
    se = np.sqrt(((km - p * nm) ** 2).sum() / (M * (M - 1))) / nm.mean()
    t = stats.t.ppf(0.975, M - 1)
    lo_w, hi_w = wilson(k, n)
    print(f"p (assenza imprevista) = {p:.4f}")
    print(f"  IC95% a blocchi mensili ({M} mesi) = [{p - t * se:.4f}, {p + t * se:.4f}]   <- da usare")
    print(f"  IC95% Wilson sulle giornate       = [{lo_w:.4f}, {hi_w:.4f}]   (troppo stretto: giornate correlate)")

    # 2. stagionalità: tabella mese x (malati, presenti)
    df["mese"] = df["data"].dt.month
    df["non_malati"] = df["organico"] - df["assenti_ferie"] - df["assenti_malattia"]
    tab = (df.groupby("mese")[["assenti_malattia", "non_malati"]].sum()
             .rename(columns={"assenti_malattia": "malati"}))
    chi2, pv, dof, _ = stats.chi2_contingency(tab.to_numpy())
    print(f"\nStagionalità - chi2 = {chi2:.1f}, gdl = {dof}, p-value = {pv:.4g}")
    print("  (le giornate correlate rendono il test ottimista: considerare significativo solo un p-value molto piccolo)")
    print("  -> " + ("le assenze variano con il mese (si rifiuta H0)" if pv < 0.05
                     else "nessuna evidenza di stagionalità"))
    print((tab["malati"] / tab.sum(axis=1)).round(4).to_string())

    # 3. sovradispersione rispetto alla binomiale
    var_bin = (esposti * p * (1 - p)).mean()
    D = mal.var(ddof=1) / var_bin
    N = len(mal)
    stat = (N - 1) * D
    pv2 = stats.chi2.sf(stat, N - 1)
    print(f"\nIndice di dispersione (1 = binomiale): {D:.2f}   p-value = {pv2:.4g}")
    print("  -> " + ("assenze correlate: i giorni critici sono più frequenti di quanto "
                     "dica la binomiale" if pv2 < 0.05 else "compatibile con assenze indipendenti"))
    print(f"\nDa inserire in parametri.py:  P_IMPREVISTI = {p:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    analizza(sys.argv[1])

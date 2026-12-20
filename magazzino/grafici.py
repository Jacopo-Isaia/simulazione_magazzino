"""Grafici del report (PNG statici, palette categoriale validata in ordine fisso)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import parametri as P

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MESI = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TXT,
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 200,
})


def _salva(fig, out, nome):
    fig.tight_layout()
    fig.savefig(out / nome, dpi=200, facecolor="white")
    plt.close(fig)


def fig_buco_mensile(out, ris):
    r = ris["Attuale"]
    pres = r["mese_presenti"]
    fab = np.array([22 * (1 + P.AUMENTO_PICCO) if m + 1 in P.MESI_PICCO else 22 for m in range(12)])
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(12)
    ax.bar(x, pres, width=0.62, color=S1, label="Operai presenti in media (22 a organico)", zorder=2)
    ax.step(np.r_[x - 0.5, 11.5], np.r_[fab, fab[-1]], where="post", color=S2, lw=2,
            label="Fabbisogno giornaliero", zorder=3)
    for i in (0, 7, 11):
        ax.annotate(f"{pres[i]:.1f}", (i, pres[i]), xytext=(0, 3), textcoords="offset points",
                    ha="center", color=TXT, fontsize=8)
    ax.set_xticks(x, MESI)
    ax.set_ylim(0, 26)
    ax.set_ylabel("operai")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    ax.grid(axis="x", visible=False)
    _salva(fig, out, "fig1_buco_mensile.png")


def fig_distribuzione(out, stat):
    """Confronto onesto: binomiale contro simulazione SOLO sulle assenze impreviste
    (pannello sinistro); a destra l'effetto delle ferie concentrate."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    k = np.array(stat["binom_imprevisti"]["k"])
    axs[0].plot(k, 100 * np.array(stat["empirica_imprevisti"]), "-o", color=S1, lw=2, ms=4,
                label="Simulazione (episodi, stagionalità)")
    axs[0].plot(k, 100 * np.array(stat["binom_imprevisti"]["binomiale"]), "-o", color=S2, lw=2, ms=4,
                label="Binomiale Bin(22; 0,084)")
    axs[0].set_title("Solo assenze impreviste", fontsize=9)
    axs[0].set_xlabel("k = assenti per malattia/infortunio")
    axs[0].set_ylabel("P(assenti ≥ k)  [%]")
    axs[0].set_xticks(k)
    axs[0].legend(fontsize=7.5, loc="upper right")
    k2 = np.array(stat["binom_totale"]["k"])
    axs[1].plot(k2, 100 * np.array(stat["empirica_totale"]), "-o", color=S1, lw=2, ms=4,
                label="Simulazione (ferie reali + imprevisti)")
    axs[1].plot(k2, 100 * np.array(stat["binom_totale"]["binomiale"]), "-o", color=S2, lw=2, ms=4,
                label=f"Binomiale Bin(22; {stat['p_assenza_totale']:.3f})")
    axs[1].set_title("Tutte le assenze (ferie comprese)", fontsize=9)
    axs[1].set_xlabel("k = assenti totali")
    axs[1].set_xticks(k2[::2])
    axs[1].legend(fontsize=7.5, loc="upper right")
    _salva(fig, out, "fig2_distribuzione_assenti.png")


def fig_curva(out, curva):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for sg, col, lab in ((False, S1, "Ferie come oggi (concentrate ad agosto)"),):
        c = curva[curva.ferie_scaglionate == sg]
        axs[0].plot(c.operai_ft, c.straord_medio_ft, "-o", color=col, lw=2, ms=4, label=lab)
        axs[1].plot(c.operai_ft, c.giorni_buco_grave, "-o", color=col, lw=2, ms=4, label=lab)
    axs[0].axhline(P.LIMITE_STRAORD_ANNUO, color=TXT2, lw=1, ls="--")
    axs[0].text(32, P.LIMITE_STRAORD_ANNUO + 8, "limite CCNL 165 h/anno", ha="right", color=TXT2, fontsize=7.5)
    axs[0].axhline(P.LIMITE_STRAORD_LEGALE, color=TXT2, lw=1, ls=":")
    axs[0].text(32, P.LIMITE_STRAORD_LEGALE + 8, "250 h: oltre solo riposi compensativi", ha="right", color=TXT2, fontsize=7.5)
    axs[0].set_title("Straordinario medio per operaio (h/anno)")
    axs[1].set_title("Giorni/anno con ≥ 1 persona mancante")
    for a in axs:
        a.set_xlabel("operai a tempo pieno (oltre al capo)")
        a.set_xticks(range(22, 33, 2))
    _salva(fig, out, "fig3_curva_fissi.png")


def fig_interinali(out, ris):
    nomi = ["B - 23 fissi + interinali", "C - Fissi + 5 part-time", "D - Mix a costo minimo", "D+ - Costo minimo + picchi"]
    nomi = [n for n in nomi if n in ris]
    fig, axs = plt.subplots(1, len(nomi), figsize=(7.2, 2.3), sharey=True)
    for a, n in zip(axs, nomi):
        y = [ris[n]["interinali_mesi"].get(m, 0) for m in range(1, 13)]
        a.bar(range(12), y, color=S3, width=0.7)
        a.set_xticks(range(12), [m[0] for m in MESI], fontsize=7)
        a.set_title(n.split(" - ")[0] + " - " + n.split(" - ")[1][:22], fontsize=8)
        a.grid(axis="x", visible=False)
    axs[0].set_ylabel("interinali in servizio")
    _salva(fig, out, "fig4_interinali_mensili.png")


def fig_confronto(out, tab):
    tab = tab.copy()
    tab["Costo vs attuale (%)"] = 100 * tab["Costo indice (ore FT eq.)"] / tab["Costo indice (ore FT eq.)"].iloc[0]
    metriche = [("Giorni con >=1 persona mancante", "Giorni/anno con ≥ 1 persona mancante"),
                ("Straord. medio per operaio FT (h)", "Straordinario medio per operaio (h)"),
                ("Persone gestite/anno", "Persone da gestire nell'anno"),
                ("Costo vs attuale (%)", "Costo annuo stimato (Attuale = 100)")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    y = np.arange(len(tab))[::-1]
    for a, (col, tit) in zip(axs.ravel(), metriche):
        v = tab[col].to_numpy()
        a.barh(y, v, color=S1, height=0.6)
        for yi, vi in zip(y, v):
            a.text(vi, yi, f" {vi:,.0f}".replace(",", "."), va="center", fontsize=7, color=TXT)
        a.set_yticks(y, [o.split(" - ")[0] for o in tab["Opzione"]], fontsize=8)
        a.set_title(tit, fontsize=8.5)
        a.set_xlim(0, v.max() * 1.22)
        a.grid(axis="y", visible=False)
    _salva(fig, out, "fig5_confronto_opzioni.png")


def fig_ombra(out, lp):
    v = np.array(lp[("ombra", False)])
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.bar(range(12), v, color=S4, width=0.6)
    ax.axhline(1.0, color=TXT2, lw=1, ls="--")
    ax.text(-0.4, 1.04, "costo di un'ora ordinaria = 1", ha="left", va="bottom", color=TXT2, fontsize=7.5)
    ax.set_xticks(range(12), MESI)
    ax.set_ylabel("costo marginale di 1 h")
    ax.grid(axis="x", visible=False)
    _salva(fig, out, "fig6_prezzi_ombra.png")


def tutti(out, sc, ris, tab, curva, stat, lp, sens, poli):
    fig_buco_mensile(out, ris)
    fig_distribuzione(out, stat)
    fig_curva(out, curva)
    fig_interinali(out, ris)
    fig_confronto(out, tab)
    fig_ombra(out, lp)

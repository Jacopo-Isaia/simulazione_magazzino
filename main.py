"""
Esegue l'intera analisi e salva risultati e grafici in ./risultati

    python main.py            (circa 2-4 minuti)
    python main.py --veloce   (meno anni simulati, per prove)
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from magazzino import parametri as P
from magazzino.parametri import Opzione
from magazzino.simulazione import Scenario
from magazzino import ottimizzazione as O
from magazzino import analitico as A
from magazzino import grafici as G
from magazzino import assegnazione as AS

OUT = Path(__file__).parent / "risultati"
OUT.mkdir(exist_ok=True)
VELOCE = "--veloce" in sys.argv
R = 120 if VELOCE else 500
R_SENS = 80 if VELOCE else 250


def riassunto(r):
    m = lambda k: float(np.mean(r[k]))
    q = lambda k, x: float(np.percentile(r[k], x))
    return {
        "Opzione": r["opzione"],
        "Operai FT": r["operai_ft"], "Part-time": r["part_time"],
        "Interinali (max/mese)": r["interinali_max_mese"],
        "Presenti medi (eq. FT)": m("presenti_medi_eq"),
        "Giorni sotto organico senza straord.": m("giorni_sotto_organico"),
        "Straordinario totale (h)": m("ore_straordinario"),
        "Straord. medio per operaio FT (h)": m("straord_medio_ft"),
        "% operai FT oltre 165 h": 100 * m("quota_ft_oltre_limite"),
        "% operai FT oltre 250 h": 100 * m("quota_ft_oltre_250h"),
        "Ore scoperte residue": m("ore_scoperte"),
        "Ore scoperte residue p90": q("ore_scoperte", 90),
        "Giorni con buco residuo": m("giorni_scoperti"),
        "Giorni con >=1 persona mancante": m("giorni_buco_grave"),
        "Giorni limitati da competenze": m("giorni_limite_competenze"),
        "Inserimenti interinali/anno": m("inserimenti_interinali"),
        "Ore di affiancamento": m("ore_affiancamento"),
        "Persone gestite/anno": m("persone_gestite"),
        "Costo indice (ore FT eq.)": m("costo_indice"),
        "Rispetta contingentamento 41%": bool(r["rispetta_contingentamento"]),
        "Giorni senza supervisore": m("giorni_senza_supervisore"),
        "Giorni capo assente": m("giorni_capo_assente"),
        "Ore inserimento nuovi assunti": (max(r["operai_ft"] - 22, 0) + r["part_time"]) * P.ORE_INSERIMENTO,
    }


def main():
    print(f"Simulazione di {R} anni per opzione...")
    sc = Scenario(R=R)
    tot_domanda = sc.domanda.sum()

    # --- quota di ore perse per competenze, stimata con organico abbondante
    r_ref = sc.valuta(Opzione("rif", 30))
    mismatch = float(r_ref["ore_perse_competenze"].mean() / tot_domanda)

    # --- ottimizzazione (PLI)
    lp = {}
    for sg in (False,):   # ferie organizzate come oggi: nessun piano ferie
        d = O.dati_mensili(sc, mismatch, scaglionate=sg)
        for nome, fissa in [("libero", {}), ("A", {"p": 0, "y": 0}),
                            ("B", {"x": 0, "p": 0}), ("C", {"x": 0, "p": 5})]:
            sol = O.risolvi(d, fissa=fissa)
            if sol is None:   # infattibile con il limite di contingentamento
                sol = O.risolvi(d, fissa=fissa, contingentamento=False)
                if sol: sol["viola_limite_30"] = True
            lp[(nome, sg)] = sol
        lp[("ombra", sg)] = O.prezzi_ombra(d, fissa={"x": 0, "p": 0})
        lp[("dati", sg)] = d

    def da_lp(nome, sg, etichetta, descr):
        s = lp[(nome, sg)]
        return Opzione(etichetta, operai_ft=22 + s["x"], part_time=s["p"],
                       interinali={m: n for m, n in s["y"].items() if n},
                       ferie_scaglionate=sg, descrizione=descr)

    opzioni = [
        Opzione("Attuale", 22, 0, {8: 3}, vice_capo=False,
                descrizione="22 operai + capo, straordinari, 3 interinali ad agosto"),
        da_lp("A", False, "A - Solo fissi", "Più assunti a tempo pieno, nessun interinale"),
        da_lp("B", False, "B - 23 fissi + interinali", "Organico invariato, interinali nei mesi critici"),
        da_lp("C", False, "C - Fissi + 5 part-time", "Proposta del committente: 5 part-time + interinali nei picchi"),
        da_lp("libero", False, "D - Mix a costo minimo", "Mix più economico secondo il modello di ottimizzazione"),
    ]
    # D+ : correzione manuale di D. Il modello PLI ragiona sulle medie mensili e
    # copre dicembre con lo straordinario; la simulazione mostra che dicembre
    # (picco + ferie di Natale + influenza) resta il mese più scoperto.
    # Si aggiungono 2 interinali da novembre, così a dicembre sono già formati.
    d_opt = opzioni[4]
    extra = dict(d_opt.interinali)
    for m in (11, 12):
        extra[m] = extra.get(m, 0) + 2
    opzioni.append(Opzione("D+ - Costo minimo + picchi", d_opt.operai_ft, d_opt.part_time, extra,
                           descrizione="D + 2 interinali a novembre-dicembre"))
    # R : raccomandata. Nella zona 26-28 fissi i costi differiscono di 1-2 punti
    # (dentro l'incertezza). Con 28 fissi lo straordinario medio scende sotto
    # le 100 h (curva sotto), nessuno supera le 165 h del CCNL e non servono
    # interinali fissi: è la soluzione più semplice sul piano amministrativo.
    opzioni.append(Opzione("R - Raccomandata: 28 fissi", 28, 0, {},
                           descrizione="28 operai + capo + vice, interinali solo come riserva"))
    ris = {}
    forbici = {}
    for op in opzioni:
        ris[op.nome] = sc.valuta(op, dettagli=True)
        if op.nome.split(" - ")[0] in ("Attuale", "A", "D"):
            # verifica dell'ipotesi di lavoro frazionabile (assegnazione intera, PLI)
            forbici[op.nome] = AS.forbice(sc, campione=300 if VELOCE else 1200)
        sc.ultimo = None
    tab = pd.DataFrame([riassunto(r) for r in ris.values()])
    tab.to_csv(OUT / "confronto_opzioni.csv", index=False, encoding="utf-8-sig")
    print(tab.round(1).T.to_string())

    # --- curva: quanti fissi?
    curva = []
    for sg in (False,):
        for n in range(22, 33):
            r = sc.valuta(Opzione(f"{n}", n, ferie_scaglionate=sg))
            curva.append({"ferie_scaglionate": sg, "operai_ft": n,
                          "straord_medio_ft": float(r["straord_medio_ft"].mean()),
                          "ore_scoperte": float(r["ore_scoperte"].mean()),
                          "giorni_buco_grave": float(r["giorni_buco_grave"].mean()),
                          "giorni_scoperti": float(r["giorni_scoperti"].mean()),
                          "costo": float(r["costo_indice"].mean())})
    curva = pd.DataFrame(curva)
    curva.to_csv(OUT / "curva_operai_fissi.csv", index=False)

    # --- statistica: assenti giornalieri tra i 22 operai attuali
    pres22 = ~(sc.prog[False][:, :, :22] | sc.sick[:, :, :22])
    assenti = 22 - pres22.sum(axis=2)
    imprevisti = sc.sick[:, :, :22].sum(axis=2)
    p_tot = float(1 - pres22.mean())
    stat = {
        "p_assenza_totale": p_tot,
        "p_imprevisti": float(sc.sick[:, :, :22].mean()),
        "binom_totale": {k: v.tolist() for k, v in A.binomiale_coda(22, p_tot, 12).items()},
        "empirica_totale": A.coda_empirica(assenti, 12).tolist(),
        "binom_imprevisti": {k: v.tolist() for k, v in A.binomiale_coda(22, P.P_IMPREVISTI, 8).items()},
        "empirica_imprevisti": A.coda_empirica(imprevisti, 8).tolist(),
        "dispersione_totale": float(A.indice_dispersione(assenti)),
        "dispersione_imprevisti": float(A.indice_dispersione(imprevisti)),
        "dispersione_binomiale_totale": 1 - p_tot,
        "dispersione_binomiale_imprevisti": 1 - P.P_IMPREVISTI,
        "assenti_media": float(assenti.mean()),
        "assenti_p90": float(np.percentile(assenti, 90)),
        "assenti_max_medio": float(assenti.max(axis=1).mean()),
        "assenti_per_mese": [float(assenti[:, sc.cal.mese == m].mean()) for m in range(1, 13)],
        "assenti_p90_mese": [float(np.percentile(assenti[:, sc.cal.mese == m], 90)) for m in range(1, 13)],
    }
    tests = {}
    for nome, r in ris.items():
        Dy = sc.cal.D
        tests[nome] = {
            "senza_straord": A.copertura_annua(Dy - r["giorni_sotto_organico"], Dy),
            "con_straord": A.copertura_annua(Dy - r["giorni_scoperti"], Dy),
        }
    stat["test"] = tests

    # --- sensibilità
    print("Analisi di sensibilità...")
    sens = []
    for p_imp in (0.04, 0.06, P.P_IMPREVISTI):
        for picco in (0.0, 0.10, 0.20):
            s2 = Scenario(R=R_SENS, seed=7, p_imprevisti=p_imp, aumento_picco=picco)
            d = O.dati_mensili(s2, mismatch)
            riga = {"p_imprevisti": p_imp, "aumento_picco": picco}
            for nome, fissa in [("A", {"p": 0, "y": 0}), ("B", {"x": 0, "p": 0}),
                                ("C", {"x": 0, "p": 5}), ("D", {})]:
                sol = O.risolvi(d, fissa=fissa)
                riga[f"{nome}_fattibile_30"] = sol is not None
                if sol is None:
                    sol = O.risolvi(d, fissa=fissa, contingentamento=False)
                riga[f"{nome}_costo"] = sol["costo"] if sol else np.nan
                riga[f"{nome}_ft"] = 22 + sol["x"] if sol else np.nan
                riga[f"{nome}_int_mesi"] = sum(sol["y"].values()) if sol else np.nan
                riga[f"{nome}_int_max"] = max(sol["y"].values()) if sol else np.nan
            r22 = s2.valuta(Opzione("x", 22))
            riga["straord_medio_22"] = float(r22["straord_medio_ft"].mean())
            riga["ore_scoperte_22"] = float(r22["ore_scoperte"].mean())
            sens.append(riga)
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensibilita.csv", index=False)
    print(sens.round(1).to_string())

    sens_costo = []
    d0 = lp[("dati", False)]
    for c_int in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        P.COSTO_ORA_INTERINALE = c_int
        s = O.risolvi(d0)
        sens_costo.append({"costo_ora_interinale": c_int, "ft": 22 + s["x"], "pt": s["p"],
                           "interinali_mesi": sum(s["y"].values()), "costo": s["costo"]})
    P.COSTO_ORA_INTERINALE = 1.20
    pd.DataFrame(sens_costo).to_csv(OUT / "sensibilita_costo_interinale.csv", index=False)

    poli = []
    for pv in (0.0, 0.2, 0.35, 0.6, 1.0):
        s3 = Scenario(R=R_SENS, seed=11, polivalenza=pv)
        for op in (Opzione("D", opzioni[4].operai_ft, opzioni[4].part_time, opzioni[4].interinali),
                   Opzione("A", opzioni[1].operai_ft)):
            r = s3.valuta(op)
            poli.append({"polivalenza": pv, "opzione": op.nome,
                         "giorni_scoperti": float(r["giorni_scoperti"].mean()),
                         "ore_scoperte": float(r["ore_scoperte"].mean()),
                         "giorni_limite_competenze": float(r["giorni_limite_competenze"].mean())})
    poli = pd.DataFrame(poli)
    poli.to_csv(OUT / "sensibilita_polivalenza.csv", index=False)
    print(poli.round(1).to_string())

    # --- scenario alternativo: domanda di agosto ridotta del 20%
    print("Scenario agosto -20%...")
    s_ago = Scenario(R=R_SENS, seed=13, fattori_mese={8: 0.8})
    r_ref2 = s_ago.valuta(Opzione("rif", 30))
    mm2 = float(r_ref2["ore_perse_competenze"].mean() / s_ago.domanda.sum())
    d_ago = O.dati_mensili(s_ago, mm2)
    ago = []
    for nome, fissa in [("A", {"p": 0, "y": 0}), ("B", {"x": 0, "p": 0}),
                        ("C", {"x": 0, "p": 5}), ("D", {})]:
        sol = O.risolvi(d_ago, fissa=fissa) or O.risolvi(d_ago, fissa=fissa, contingentamento=False)
        op = Opzione(nome, 22 + sol["x"], sol["p"], {m: n for m, n in sol["y"].items() if n})
        r = s_ago.valuta(op)
        ago.append({"opzione": nome, "ft": 22 + sol["x"], "pt": sol["p"],
                    "interinali": {m: n for m, n in sol["y"].items() if n},
                    "giorni_buco_grave": float(r["giorni_buco_grave"].mean()),
                    "straord_medio_ft": float(r["straord_medio_ft"].mean())})
    r_att = s_ago.valuta(Opzione("Attuale", 22, 0, {8: 3}, vice_capo=False))
    ago.append({"opzione": "Attuale", "ft": 22, "pt": 0, "interinali": {8: 3},
                "giorni_buco_grave": float(r_att["giorni_buco_grave"].mean()),
                "straord_medio_ft": float(r_att["straord_medio_ft"].mean())})
    pd.DataFrame(ago).to_csv(OUT / "scenario_agosto.csv", index=False)
    print(pd.DataFrame(ago).to_string())
    print("Forbice assegnazione:", forbici)

    # --- salvataggio
    def js(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, tuple): return list(o)
        raise TypeError(type(o))
    lp_out = {}
    for (nome, sg), s in lp.items():
        if nome in ("ombra", "dati"):
            lp_out[f"{nome}_{'scagl' if sg else 'attuali'}"] = (
                s.tolist() if nome == "ombra" else {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in s.items()})
        else:
            lp_out[f"{nome}_{'scagl' if sg else 'attuali'}"] = {
                k: v for k, v in s.items() if k != "o"} | {"straord_tot": float(s["o"].sum())}
    mensile = {n: {"sotto_organico": r["mese_sotto_organico_ore"], "straordinario": r["mese_straordinario"],
                   "scoperte": r["mese_scoperte"], "presenti": r["mese_presenti"],
                   "interinali": r["interinali_mesi"], "collo_bottiglia": r["collo_bottiglia"]}
               for n, r in ris.items()}
    with open(OUT / "risultati.json", "w", encoding="utf-8") as f:
        json.dump({"R": R, "mismatch_quota": mismatch, "forbici": forbici, "agosto": ago,
                   "presenti_medi_22": float(pres22.sum(axis=2).mean()),
                   "giorni_lavorativi": int(sc.cal.D),
                   "giorni_assenza_prog": float(sc.prog[False][:, :, :22].sum(axis=1).mean()),
                   "giorni_assenza_imprev": float(sc.sick[:, :, :22].sum(axis=1).mean()), "lp": lp_out, "statistica": stat,
                   "mensile": mensile, "domanda_mese": [float(sc.domanda[sc.cal.mese == m].sum())
                                                        for m in range(1, 13)],
                   "giorni_mese": sc.cal.giorni_per_mese.tolist()},
                  f, default=js, ensure_ascii=False, indent=1)

    G.tutti(OUT, sc, ris, tab, curva, stat, lp, sens, poli)
    print("Fatto. Risultati in", OUT)


if __name__ == "__main__":
    main()

"""Beispiel mit eigenen (fiktiven) Daten: 10 Getränke-/Lebensmittelartikel eines Lagers.

Annahmen: Periode = 1 Tag, w = Palettenstellplätze je Einheit (Karton),
V = 33 Paletten (Sattelzug), A = 600 € je LKW, L = 2 Tage.
Ausgabe in results/beispiel_*.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ftl_model import Instance, run_instance, trace_ftl
from plotstyle import apply_style, PALETTE

apply_style()
data = pd.read_csv("beispieldaten.csv")
L, V, A = 2, 33.0, 600.0

inst = Instance(mu=data.mu.values.astype(float), cv=data.cv.values.astype(float),
                h=data.h.values.astype(float), b=data.b.values.astype(float),
                w=data.w.values.astype(float), L=L, V=V, A=A)

# --- Parameter der Politik ---------------------------------------------------
S, G = inst.newsboy()
par = data[["artikel", "bezeichnung", "mu", "cv", "h", "b", "w"]].copy()
par["Servicegrad_b/(b+h)"] = data.b / (data.b + data.h)
par["S_i (Newsboy)"] = S.round(1)
par["G_i(S_i) €/Tag"] = G.round(2)
par["Volumen mu*w"] = (data.mu * data.w).round(3)
par.to_csv("results/beispiel_parameter.csv", index=False)
print(par.to_string(index=False))
print(f"\nE[D0] = {inst.ED0:.2f} Paletten/Tag, V = {V}, E[D0]/V = {inst.ED0 / V:.3f}")
print(f"S0 = {inst.S0():.2f} Paletten")

# --- Simulation: FTL vs. Full Service vs. untere Schranke --------------------
res = run_instance(inst, runs=10, periods=20_000, warmup=500, seed=1)
summary = pd.DataFrame({
    "Politik": ["FTL (Kiesmüller)", "Full Service (unkoordiniert)", "Untere Schranke"],
    "Lagerkosten": [res["FT_hold"], res["P_hold"], np.nan],
    "Fehlmengenkosten": [res["FT_back"], res["P_back"], np.nan],
    "Lager+Fehlmenge": [res["FT_hold"] + res["FT_back"], res["P_hold"] + res["P_back"],
                        res["LOW_inventory"]],
    "Transportkosten": [res["FT_transport"], res["P_transport"], res["LOW_transport"]],
    "LKW je Tag": [res["FT_trucks"], res["P_trucks"], inst.ED0 / V],
    "Gesamtkosten €/Tag": [res["C_FT"], res["C_P_sim"], res["LOW"]],
})
summary["Ø LKW-Auslastung"] = [1.0, inst.ED0 / V / res["P_trucks"], 1.0]
summary.round(2).to_csv("results/beispiel_kostenvergleich.csv", index=False)
print("\n", summary.round(2).to_string(index=False))
print(f"\nΔLOW = {res['dLOW']:.2f} %   Ersparnis ggü. Full Service = "
      f"{(res['C_P_sim'] - res['C_FT']) / res['C_P_sim'] * 100:.2f} %")

# --- Spur der ersten 30 Tage ---------------------------------------------------
rec, S, S0 = trace_ftl(inst, periods=60, seed=3)
rows = []
for r in rec[:30]:
    row = {"Tag": r["t"], "Inv.-Pos. aggr. (Pal.)": round(r["aggY"], 2),
           "S0 - Y (Pal.)": round(S0 - r["aggY"], 2), "LKW M_t": r["M"]}
    for i, a in enumerate(data.artikel):
        row[f"O_{a}"] = round(r["O"][i], 1)
    rows.append(row)
trace = pd.DataFrame(rows)
trace.to_csv("results/beispiel_spur_30tage.csv", index=False)
print("\n", trace.iloc[:, :4].to_string(index=False))

# --- Diagramme -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.2))
pol = ["FTL", "Full Service", "Untere\nSchranke"]
inv = summary["Lager+Fehlmenge"].values
tr = summary["Transportkosten"].values
ax.bar(pol, inv, color=PALETTE[0], label="Lager- + Fehlmengenkosten", width=0.55)
ax.bar(pol, tr, bottom=inv, color=PALETTE[1], label="Transportkosten", width=0.55)
for x, tot in enumerate(inv + tr):
    ax.text(x, tot + 8, f"{tot:,.0f} €", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("€ je Tag")
ax.set_title("Beispiel: Kosten je Tag nach Politik")
ax.legend(frameon=False, loc="upper right")
ax.set_ylim(0, (inv + tr).max() * 1.15)
fig.tight_layout()
fig.savefig("results/beispiel_kostenvergleich.png", dpi=160)

T = len(rec)
t = np.array([r["t"] for r in rec])
Inet = np.array([r["I"] for r in rec])
M = np.array([r["M"] for r in rec])
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1.2]))
for j, i in enumerate([0, 3, 5, 7]):
    a1.plot(t, Inet[:, i], color=PALETTE[j], lw=1.6, label=data.bezeichnung[i])
a1.axhline(0, color="#888", lw=0.8)
a1.set_ylabel("Netto-Bestand (Kartons)")
a1.set_title("Beispiel: Netto-Bestand ausgewählter Artikel und LKW-Abrufe (60 Tage)")
a1.legend(frameon=False, ncol=2, fontsize=9)
a2.bar(t, M, color=PALETTE[1], width=0.8)
a2.set_ylabel("LKW M_t")
a2.set_xlabel("Tag")
a2.set_yticks(range(0, int(M.max()) + 1))
fig.tight_layout()
fig.savefig("results/beispiel_zeitreihe.png", dpi=160)
print("\nDiagramme gespeichert.")

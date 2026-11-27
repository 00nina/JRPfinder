"""Erzeugt Tabellen (Excel/CSV) und Diagramme aus results/tables_A1_A2.csv."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plotstyle import apply_style, PALETTE

apply_style()
df = pd.read_csv("results/tables_A1_A2.csv")
df["dLOW_se"] = df.C_FT_se / df.LOW * 100

# --- Tabellen -------------------------------------------------------------------
cols = {"A": "A", "N": "N", "V_factor": "V / E[D0]", "cv": "c_D", "b": "b",
        "dLOW_paper": "ΔLOW Paper %", "dLOW": "ΔLOW Nachbau %", "dLOW_se": "± SE %",
        "dP_paper": "ΔP Paper %", "dP_paperconv": "ΔP Nachbau (Paper-Konv.) %",
        "dP": "ΔP Nachbau (Gl. 14 exakt) %",
        "C_FT": "C_FT €", "LOW": "LOW €", "C_P": "C_P (Gl.14) €",
        "FT_trucks": "LKW/Per. FTL", "P_trucks": "LKW/Per. Full Service"}
with pd.ExcelWriter("results/tabellen_A1_A2.xlsx", engine="openpyxl") as xw:
    for tab in ["A1", "A2"]:
        t = df[df.table == tab][list(cols)].rename(columns=cols).round(2)
        t.to_excel(xw, sheet_name=f"Tabelle {tab}", index=False)
        t.to_csv(f"results/tabelle_{tab}.csv", index=False)
        ws = xw.sheets[f"Tabelle {tab}"]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(9, len(str(col[0].value)) + 2)
    # Abweichungsstatistik
    stat = pd.DataFrame({
        "Kennzahl": ["ΔLOW", "ΔP (Paper-Konvention)", "ΔP (Gl. 14 exakt)"],
        "mittl. abs. Abweichung zum Paper (%-Pkt.)": [
            (df.dLOW - df.dLOW_paper).abs().mean(),
            (df.dP_paperconv - df.dP_paper).abs().mean(),
            (df.dP - df.dP_paper).abs().mean()],
        "Korrelation mit Paper": [
            np.corrcoef(df.dLOW, df.dLOW_paper)[0, 1],
            np.corrcoef(df.dP_paperconv, df.dP_paper)[0, 1],
            np.corrcoef(df.dP, df.dP_paper)[0, 1]],
    }).round(3)
    stat.to_excel(xw, sheet_name="Abweichung", index=False)
print(stat.to_string(index=False))

# --- 1. Paper vs. Nachbau (Streudiagramme) ---------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
ax = axs[0]
ax.errorbar(df.dLOW_paper, df.dLOW, yerr=1.96 * df.dLOW_se, fmt="o", ms=4,
            color=PALETTE[0], ecolor="#9db8db", elinewidth=1, capsize=0)
m = max(df.dLOW.max(), df.dLOW_paper.max()) * 1.05
ax.plot([-2, m], [-2, m], color="#888", lw=0.8, ls="--")
ax.set_xlabel("ΔLOW Paper (%)")
ax.set_ylabel("ΔLOW Nachbau (%)")
ax.set_title("Abstand zur unteren Schranke")
ax.grid(axis="x", color="#e3e3e3")
ax = axs[1]
ax.scatter(df.dP_paper, df.dP_paperconv, s=18, color=PALETTE[0],
           label="Full-Service-LKW = E[D0]/V + 1 (Paper-Konvention)")
ax.scatter(df.dP_paper, df.dP, s=18, color=PALETTE[1], marker="s",
           label="Full-Service-LKW = E[⌈D0/V⌉] (Gl. 14 exakt)")
lo, hi = min(df.dP.min(), 0) - 2, df.dP_paper.max() + 3
ax.plot([lo, hi], [lo, hi], color="#888", lw=0.8, ls="--")
ax.set_xlabel("ΔP Paper (%)")
ax.set_ylabel("ΔP Nachbau (%)")
ax.set_title("Ersparnis ggü. Full-Service-Politik")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.grid(axis="x", color="#e3e3e3")
fig.tight_layout()
fig.savefig("results/vergleich_paper_nachbau.png", dpi=160)

# --- 2. Tabelle A1: Einfluss der LKW-Kapazität ------------------------------------
a1 = df[df.table == "A1"]
fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, cv in zip(axs, [0.4, 1.0, 1.6]):
    sub = a1[a1.cv == cv]
    for j, b in enumerate([9, 19, 99]):
        s = sub[sub.b == b].sort_values("V_factor")
        ax.plot(s.V_factor, s.dLOW, marker="o", color=PALETTE[j], label=f"b = {b}")
        ax.plot(s.V_factor, s.dLOW_paper, marker="x", ls=":", color=PALETTE[j], alpha=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.set_title(f"c_D = {cv}")
    ax.set_xlabel("V / E[D0]")
axs[0].set_ylabel("ΔLOW (%)")
axs[0].legend(frameon=False, title="— Nachbau   ··· Paper", title_fontsize=8)
fig.suptitle("Tabelle A1 (N = 16, A = 1000, L = 1): Abstand zur unteren Schranke",
             fontweight="bold")
fig.tight_layout()
fig.savefig("results/A1_dLOW_kapazitaet.png", dpi=160)

fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, cv in zip(axs, [0.4, 1.0, 1.6]):
    sub = a1[a1.cv == cv]
    for j, b in enumerate([9, 19, 99]):
        s = sub[sub.b == b].sort_values("V_factor")
        ax.plot(s.V_factor, s.dP_paperconv, marker="o", color=PALETTE[j], label=f"b = {b}")
        ax.plot(s.V_factor, s.dP_paper, marker="x", ls=":", color=PALETTE[j], alpha=0.8)
        ax.plot(s.V_factor, s.dP, marker="s", ms=3, ls="--", lw=0.9, color=PALETTE[j], alpha=0.5)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.set_title(f"c_D = {cv}")
    ax.set_xlabel("V / E[D0]")
axs[0].set_ylabel("ΔP (%)")
axs[0].legend(frameon=False, title="— Nachbau (Paper-Konv.)  ··· Paper\n- - Nachbau (Gl. 14 exakt)",
              title_fontsize=8)
fig.suptitle("Tabelle A1 (N = 16, A = 1000, L = 1): Ersparnis ggü. Full Service",
             fontweight="bold")
fig.tight_layout()
fig.savefig("results/A1_dP_kapazitaet.png", dpi=160)

# --- 3. Tabelle A2: Einfluss der Fixkosten A und der Artikelzahl N ----------------
a2 = df[df.table == "A2"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
sub = a2[a2.N == 8]
for j, cv in enumerate([0.4, 1.0, 1.6]):
    s = sub[(sub.cv == cv) & (sub.b == 19)].sort_values("A")
    ax.plot(s.A, s.dP_paperconv, marker="o", color=PALETTE[j], label=f"c_D = {cv}")
    ax.plot(s.A, s.dP_paper, marker="x", ls=":", color=PALETTE[j], alpha=0.8)
    ax.plot(s.A, s.dP, marker="s", ms=3, ls="--", lw=0.9, color=PALETTE[j], alpha=0.5)
ax.set_xscale("log", base=2)
ax.set_xticks([250, 500, 1000, 2000], ["250", "500", "1000", "2000"])
ax.set_xlabel("Fixkosten je LKW A")
ax.set_ylabel("ΔP (%)")
ax.set_title("N = 8, V = E[D0], b = 19")
ax.legend(frameon=False, fontsize=8,
          title="— Nachbau (Paper-Konv.)  ··· Paper\n- - Nachbau (Gl. 14 exakt)", title_fontsize=8)
ax = axs[1]
sub = df[(df.A == 1000) & (df.V_factor == 1.0)]
for j, cv in enumerate([0.4, 1.0, 1.6]):
    s = sub[(sub.cv == cv) & (sub.b == 19)].sort_values("N")
    ax.plot(s.N, s.dLOW, marker="o", color=PALETTE[j], label=f"c_D = {cv}")
    ax.plot(s.N, s.dLOW_paper, marker="x", ls=":", color=PALETTE[j], alpha=0.8)
ax.set_xscale("log", base=2)
ax.set_xticks([4, 8, 16], ["4", "8", "16"])
ax.set_xlabel("Anzahl Artikel N")
ax.set_ylabel("ΔLOW (%)")
ax.set_title("A = 1000, V = E[D0], b = 19")
ax.legend(frameon=False, fontsize=8, title="— Nachbau  ··· Paper", title_fontsize=8)
fig.suptitle("Tabelle A2: Einfluss von Fixkosten und Artikelzahl", fontweight="bold")
fig.tight_layout()
fig.savefig("results/A2_fixkosten_artikel.png", dpi=160)

# --- 4. Kostenzerlegung ------------------------------------------------------------
sel = a1[(a1.b == 19)].sort_values(["cv", "V_factor"])
lab = [f"c={r.cv}\nV={r.V_factor:g}" for r in sel.itertuples()]
x = np.arange(len(sel))
fig, ax = plt.subplots(figsize=(11, 4.3))
wdt = 0.38
ax.bar(x - wdt / 2, sel.FT_hold + sel.FT_back, wdt, color=PALETTE[0], label="FTL: Lager + Fehlmenge")
ax.bar(x - wdt / 2, sel.FT_transport, wdt, bottom=sel.FT_hold + sel.FT_back, color="#9db8db",
       label="FTL: Transport")
ax.bar(x + wdt / 2, sel.LOW_inventory, wdt, color=PALETTE[1], label="Full Service: Lager + Fehlmenge")
ax.bar(x + wdt / 2, sel.C_P - sel.LOW_inventory, wdt, bottom=sel.LOW_inventory, color="#f0c595",
       label="Full Service: Transport (Gl. 14)")
ax.set_xticks(x, lab, fontsize=8)
ax.set_ylabel("Kosten je Periode")
ax.set_title("Kostenzerlegung (Tabelle A1, b = 19): FTL-Politik vs. Full Service")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig("results/A1_kostenzerlegung.png", dpi=160)
print("fertig")

# Nachbau: Kiesmüller (2009) – Multi-Item-Bestellpolitik mit vollen LKW-Ladungen

G.P. Kiesmüller (2009): *A multi-item periodic replenishment policy with full truckloads*,
Int. J. Production Economics 118, 275–281.

## Dateien

| Datei | Inhalt |
|---|---|
| `ftl_model.py` | Kernmodell: Nachfrageverteilungen, Newsboy, S0, LKW-Regel (Gl. 2), Allokation (Gl. 7–11), untere Schranke (Gl. 12), Full Service (Gl. 14), Simulation |
| `run_tables.py` | Rechnet die 72 Zeilen der Tabellen A1/A2 nach (10 Läufe × 40 000 Perioden, ~5 min) |
| `make_report.py` | Erzeugt Excel/CSV-Tabellen und Diagramme |
| `run_example.py` | Beispiel mit eigenen Daten (`beispieldaten.csv`) |
| `paper_tables.csv` | Originalwerte aus dem Paper (ΔLOW, ΔP) |
| `results/` | Alle Ergebnisse (Tabellen `.xlsx`/`.csv`, Diagramme `.png`) |

```bash
pip install numpy scipy numba pandas matplotlib openpyxl
python run_tables.py && python make_report.py
python run_example.py
```

## Modell in Kürze

1. **Anzahl LKW** in Periode t: `M_t = round((S0 − Σ Y_i,t·w_i) / V)`, mit `S0 = Σ S_i·w_i`
   und `S_i` aus der Newsboy-Bedingung `F_{D_i(L+1)}(S_i) = b_i/(b_i+h_i)`.
2. **Allokation** der Kapazität `M_t·V`: minimiere `Σ G_i(Ŝ_i)` unter `Σ (Ŝ_i − Y_i)·w_i = M_t·V`, `Ŝ_i ≥ Y_i`.
   KKT-Bedingung: `F(Ŝ_i) = (b_i + λ w_i)/(h_i + b_i)`, λ per Bisektion.
   Das Vorgehen aus dem Paper (Artikel mit negativer Menge auf 0 setzen und neu lösen)
   ist äquivalent zu `O_i(λ) = max(0, Ŝ_i(λ) − Y_i)` mit `Σ O_i(λ) w_i = M_t V`. Genau das wird gelöst.

## Getroffene Annahmen (im Paper nicht eindeutig)

| Punkt | Umsetzung |
|---|---|
| Nachfrageverteilung | Zwei-Momenten-Fit nach Tijms: Mixed Erlang für c ≤ 1, H2 (balanced means) für c > 1 |
| Verteilung D(L+1) | numerisch exakt per FFT-Faltung (mit Monte Carlo geprüft, Abweichung < 0,1 %) |
| c_D | Variationskoeffizient (nicht quadriert) |
| Mittlere Nachfragen | ¼ große Artikel ~ U(50,80), ¾ kleine ~ U(10,40), fester Seed je N. Die Originalwerte sind nicht veröffentlicht. |
| M_t < 0 | wird auf 0 gesetzt |
| Bedingung (9) | als `Ŝ_i ≥ Y_i` gelesen (im Paper steht `I_i,t`, vermutlich ein Tippfehler) |
| Ablauf | Ankunft → Nachfrage → Kosten auf Netto-Bestand am Periodenende → Bestellung |
| Warm-up | 500 Perioden |

## Ergebnisse

* **ΔLOW** (Abstand zur unteren Schranke) wird gut reproduziert: Korrelation 0,99,
  mittlere Abweichung ≈ 0,65 %-Punkte. Die Muster aus Abschnitt 4.1 sind alle sichtbar:
  ΔLOW wächst stark mit V/E[D0], ist bei geringer Variabilität am größten und sinkt mit A.
* **ΔP** (Ersparnis gegenüber Full Service): Die Paper-Werte lassen sich **nur** reproduzieren,
  wenn man der Full-Service-Politik **E[D0]/V + 1** LKW je Periode zuordnet
  (Korrelation 0,998, Abweichung ≈ 0,5 %-Punkte).
  Mit Gl. (14) wörtlich genommen, also E[⌈D0/V⌉] ≈ E[D0]/V + 0,5, sind die Ersparnisse
  nur etwa halb so groß. Bei V = 2·E[D0], c = 0,4, b = 99 ist die FTL-Politik dann sogar schlechter (−20 %).
  Die implizite LKW-Zahl lässt sich aus den Paper-Werten zurückrechnen. Sie liegt in allen 72 Zeilen
  bei 2,0 (V = E[D0]), 3,0 (V = 0,5 E[D0]) bzw. 1,5 (V = 2 E[D0]), also bei E[D0]/V + 1.
  Beide Varianten sind in den Tabellen ausgewiesen.
* Einige ΔLOW-Werte bei c = 1,6 sind leicht negativ (bis −0,2 %). Das ist Simulationsrauschen:
  Im selben Zufallsstrom liegen die Lagerkosten der FTL-Politik immer über denen der
  Full-Service-Politik. Die Stichprobe war nur etwas „günstiger“ als der Erwartungswert.
* Die Politik selbst hängt nicht von A ab. Daher ist die absolute Mehrkostendifferenz zur Schranke
  für alle A gleich, im Paper streut sie etwas stärker.

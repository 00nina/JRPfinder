"""Rechnet die Tabellen A1/A2 des Papers nach (L=1, h=1).

Ausgabe: results/tables_A1_A2.csv  (+ Excel)
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ftl_model import paper_instance, run_instance

RUNS, PERIODS, WARMUP = 10, 40_000, 500


def one(d):
    row = pd.Series(d)
    inst = paper_instance(row.A, int(row.N), row.V_factor, row.cv, row.b, L=1)
    r = run_instance(inst, runs=RUNS, periods=PERIODS, warmup=WARMUP, seed=42)
    # Paper-Konvention für den Full-Service-Transport (siehe README):
    #   E[D0]/V + 1 LKW je Periode
    C_P_paper = r["LOW_inventory"] + row.A * (inst.ED0 / inst.V + 1)
    r["C_P_paperconv"] = C_P_paper
    r["dP_paperconv"] = (C_P_paper - r["C_FT"]) / C_P_paper * 100
    return {**d, **{k: float(v) for k, v in r.items()}}


if __name__ == "__main__":
    ref = pd.read_csv("paper_tables.csv")
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, ref.to_dict('records')))
    df = pd.DataFrame(rows)
    df.to_csv("results/tables_A1_A2.csv", index=False)
    print(f"{len(df)} Instanzen in {time.time() - t0:.0f} s")
    cols = ["table", "A", "N", "V_factor", "cv", "b", "dLOW_paper", "dLOW",
            "dP_paper", "dP", "dP_paperconv"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df[cols].round(2).to_string(index=False))

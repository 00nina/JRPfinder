"""
Nachbau von: G.P. Kiesmüller (2009), "A multi-item periodic replenishment policy
with full truckloads", Int. J. Production Economics 118, 275-281.

Inhalt
------
* Nachfrageverteilung je Periode: Zwei-Momenten-Fit nach Tijms
    - c <= 1 : Mixed Erlang (E_{k-1}, E_k) mit gleicher Rate
    - c  > 1 : Hyperexponential H2 mit "balanced means"
* Verteilung von D_i(L+1) numerisch exakt (FFT-Faltung der Periodenverteilung)
* FTL-Politik (Abschnitt 3): M_t nach Gl. (2), Allokation nach Gl. (7)-(11)
  inkl. Behandlung negativer Bestellmengen
* Benchmarks: untere Schranke LOW (Gl. 12), Full-Service-Politik C_P (Gl. 14)
* Diskrete Simulation (numba) mit gemeinsamen Zufallszahlen für FTL und Full Service

Zeitablauf je Periode t (Annahme, konsistent mit dem myopischen Ansatz):
  1. Ankunft der Bestellung, die am Ende von Periode t-L-1 aufgegeben wurde
  2. Nachfrage D_t, Rückstände werden vorgemerkt
  3. Lager- und Fehlmengenkosten auf den Netto-Bestand am Periodenende
  4. Review der Inventurposition, Bestellung (Ankunft zu Beginn von t+L+1)
=> Netto-Bestand am Ende von t+L+1 = Y_t + O_t - D(t+1..t+L+1), also D(L+1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Nachfrageverteilung (normiert auf Mittelwert 1 je Periode)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodDist:
    """Normierte Periodennachfrage (Mittelwert 1) mit Variationskoeffizient cv."""
    kind: str          # "mixed_erlang" | "h2" | "exp"
    params: tuple

    # --- Konstruktion -----------------------------------------------------
    @staticmethod
    def fit(cv: float) -> "PeriodDist":
        c2 = cv * cv
        if abs(c2 - 1.0) < 1e-12:
            return PeriodDist("exp", (1.0,))
        if c2 < 1.0:
            # Tijms: k mit 1/k <= c2 <= 1/(k-1)
            k = int(math.ceil(1.0 / c2))
            p = (k * c2 - math.sqrt(k * (1 + c2) - k * k * c2)) / (1 + c2)
            mu = k - p                       # Mittelwert 1
            return PeriodDist("mixed_erlang", (k, p, mu))
        # H2 mit balanced means
        p1 = 0.5 * (1 + math.sqrt((c2 - 1) / (c2 + 1)))
        p2 = 1 - p1
        return PeriodDist("h2", (p1, 2 * p1, 2 * p2))

    # --- CDF ---------------------------------------------------------------
    def cdf(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "exp":
            return stats.expon.cdf(x)
        if self.kind == "mixed_erlang":
            k, p, mu = self.params
            return p * stats.gamma.cdf(x, k - 1, scale=1 / mu) + \
                (1 - p) * stats.gamma.cdf(x, k, scale=1 / mu)
        p1, m1, m2 = self.params
        return p1 * stats.expon.cdf(x, scale=1 / m1) + \
            (1 - p1) * stats.expon.cdf(x, scale=1 / m2)

    # --- Stichprobe --------------------------------------------------------
    def sample(self, rng: np.random.Generator, size) -> np.ndarray:
        if self.kind == "exp":
            return rng.exponential(1.0, size)
        if self.kind == "mixed_erlang":
            k, p, mu = self.params
            shape = np.where(rng.random(size) < p, k - 1, k)
            return rng.gamma(shape, 1 / mu)
        p1, m1, m2 = self.params
        rate = np.where(rng.random(size) < p1, m1, m2)
        return rng.exponential(1.0, size) / rate

    @property
    def slowest_rate(self) -> float:
        if self.kind == "exp":
            return 1.0
        if self.kind == "mixed_erlang":
            return self.params[2]
        return min(self.params[1], self.params[2])


@dataclass
class LeadTimeDemand:
    """Normierte Verteilung von D(n) = Summe von n Periodennachfragen (Mittelwert n).

    x[j]: Stützstelle, F[j]: CDF, H[j] = Integral_0^x F(u) du = E[(x - D)^+]
    """
    n: int
    x: np.ndarray
    F: np.ndarray
    H: np.ndarray

    def quantile(self, p):
        return np.interp(p, self.F, self.x)

    def e_overage(self, s):            # E[(s - D)^+]
        s = np.asarray(s, float)
        return np.where(s <= self.x[-1], np.interp(s, self.x, self.H),
                        self.H[-1] + (s - self.x[-1]))

    def e_underage(self, s):           # E[(D - s)^+] = E[D] - s + E[(s-D)^+]
        return self.n - np.asarray(s, float) + self.e_overage(s)


@lru_cache(maxsize=None)
def lead_time_demand(cv: float, n: int, grid: int = 2 ** 15) -> LeadTimeDemand:
    """Numerische n-fache Faltung der Periodenverteilung (FFT)."""
    d = PeriodDist.fit(cv)
    # Obergrenze so wählen, dass die Restwahrscheinlichkeit vernachlässigbar ist
    xmax = n + 12 * cv * math.sqrt(n) + (40 + 5 * math.log(n)) / d.slowest_rate
    dx = xmax / grid
    edges = np.arange(grid + 1) * dx
    pmf1 = np.diff(d.cdf(edges))                 # Masse je Bin, Bin-Mitte
    pmf = pmf1.copy()
    L2 = 2 * grid
    f1 = np.fft.rfft(pmf1, L2)
    for _ in range(n - 1):
        pmf = np.fft.irfft(np.fft.rfft(pmf, L2) * f1, L2)[:grid]
        pmf = np.clip(pmf, 0, None)
    # Summe von n Bin-Mitten: Index m <-> (m + n/2) dx; CDF am rechten Rand
    x = (np.arange(grid) + n * 0.5 + 0.5) * dx
    F = np.minimum(np.cumsum(pmf), 1.0)
    # an x=0 verankern
    x = np.concatenate([[0.0], x])
    F = np.concatenate([[0.0], F])
    H = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(x))])
    # F streng monoton für die Interpolation (Quantile)
    F = np.maximum.accumulate(F + np.arange(F.size) * 1e-15)
    return LeadTimeDemand(n, x, F, H)


# ---------------------------------------------------------------------------
# 2. Problemdefinition
# ---------------------------------------------------------------------------


@dataclass
class Instance:
    mu: np.ndarray        # mittlere Nachfrage je Periode und Artikel
    cv: np.ndarray        # Variationskoeffizient der Periodennachfrage
    h: np.ndarray         # Lagerkostensatz je Einheit und Periode
    b: np.ndarray         # Fehlmengenkostensatz je Einheit und Periode
    w: np.ndarray         # Volumen je Einheit
    L: int                # Lieferzeit in Perioden
    V: float              # LKW-Kapazität (Volumen)
    A: float              # Fixkosten je LKW

    @property
    def N(self):
        return len(self.mu)

    @property
    def ED0(self):        # E[D0] = erwartetes Nachfragevolumen je Periode
        return float(np.sum(self.mu * self.w))

    def ltd(self, i) -> LeadTimeDemand:
        return lead_time_demand(round(float(self.cv[i]), 6), self.L + 1)

    # Newsboy-Lösung (Gl. 5) und Kosten G_i(S_i) (Gl. 4)
    def newsboy(self):
        S = np.empty(self.N)
        G = np.empty(self.N)
        for i in range(self.N):
            ltd = self.ltd(i)
            s = ltd.quantile(self.b[i] / (self.b[i] + self.h[i]))
            S[i] = self.mu[i] * s
            G[i] = self.mu[i] * (self.h[i] * ltd.e_overage(s) +
                                 self.b[i] * ltd.e_underage(s))
        return S, G

    def S0(self):         # Gl. (6)
        S, _ = self.newsboy()
        return float(np.sum(S * self.w))

    def lower_bound(self):  # Gl. (12)
        _, G = self.newsboy()
        return float(G.sum() + self.A * self.ED0 / self.V)

    def quantile_tables(self):
        """Pro Artikel x- und F-Tabelle der normierten D(L+1)-Verteilung (für numba)."""
        tabs = [self.ltd(i) for i in range(self.N)]
        G = max(t.x.size for t in tabs)
        X = np.empty((self.N, G))
        F = np.empty((self.N, G))
        for i, t in enumerate(tabs):
            X[i] = np.interp(np.linspace(0, 1, G), np.linspace(0, 1, t.x.size), t.x)
            F[i] = np.interp(X[i], t.x, t.F)
            F[i] = np.maximum.accumulate(F[i] + np.arange(G) * 1e-15)
        return X, F

    def sample_demand(self, rng, T):
        D = np.empty((T, self.N))
        for i in range(self.N):
            D[:, i] = self.mu[i] * PeriodDist.fit(float(self.cv[i])).sample(rng, T)
        return D


# ---------------------------------------------------------------------------
# 3. Allokation der LKW-Kapazität (Gl. 7-11) und Simulation
# ---------------------------------------------------------------------------


@njit(cache=True)
def _quantile(Xi, Fi, p):
    """Lineare Interpolation der inversen CDF."""
    if p <= Fi[0]:
        return Xi[0]
    n = Fi.size
    if p >= Fi[n - 1]:
        return Xi[n - 1]
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if Fi[mid] <= p:
            lo = mid
        else:
            hi = mid
    t = (p - Fi[lo]) / (Fi[hi] - Fi[lo])
    return Xi[lo] + t * (Xi[hi] - Xi[lo])


@njit(cache=True)
def allocate(Y, cap, mu, h, b, w, X, F, out_S):
    """Löst min sum_i G_i(S_i) s.t. sum_i (S_i - Y_i) w_i = cap, S_i >= Y_i.

    KKT: F_i(S_i) = (b_i + lam w_i)/(h_i + b_i) für bestellte Artikel (Gl. 11).
    Das im Paper beschriebene Vorgehen (Artikel mit negativer Bestellmenge
    auf 0 setzen und neu lösen) führt auf genau diese Lösung:
        O_i(lam) = max(0, S_i(lam) - Y_i),   sum_i O_i(lam) w_i = cap.
    lam wird per Bisektion bestimmt. Gibt die Bestellmengen zurück.
    """
    N = Y.size
    lo = 0.0
    hi = 0.0
    for i in range(N):
        lo = min(lo, -b[i] / w[i])
        hi = max(hi, h[i] / w[i])
    O = np.zeros(N)
    for _ in range(80):
        lam = 0.5 * (lo + hi)
        vol = 0.0
        for i in range(N):
            p = (b[i] + lam * w[i]) / (h[i] + b[i])
            p = min(max(p, 0.0), 1.0)
            s = mu[i] * _quantile(X[i], F[i], p)
            out_S[i] = s
            o = s - Y[i]
            vol += (o if o > 0 else 0.0) * w[i]
        if vol < cap:
            lo = lam
        else:
            hi = lam
    # Bestellmengen bei lam = hi (Volumen >= cap), exakt auf cap skalieren
    vol = 0.0
    for i in range(N):
        p = (b[i] + hi * w[i]) / (h[i] + b[i])
        p = min(max(p, 0.0), 1.0)
        s = mu[i] * _quantile(X[i], F[i], p)
        out_S[i] = s
        o = s - Y[i]
        O[i] = o if o > 0 else 0.0
        vol += O[i] * w[i]
    if vol > 0:
        O *= cap / vol
    return O


@njit(cache=True)
def simulate_ftl(D, mu, h, b, w, X, F, L, V, A, S0, S_init, warmup):
    """Simuliert die FTL-Politik. Gibt (Lagerk., Fehlmengenk., LKW, Perioden) zurück
    und als 2. Wert die Zeitreihe (M_t) sowie Netto-Bestände für Plots."""
    T, N = D.shape
    I = S_init.copy()            # Netto-Bestand
    Y = S_init.copy()            # Inventurposition
    pipe = np.zeros((L + 1, N))
    S_hat = np.zeros(N)
    hold = 0.0
    back = 0.0
    trucks = 0.0
    M_series = np.zeros(T)
    for t in range(T):
        k = t % (L + 1)
        for i in range(N):
            I[i] += pipe[k, i]
            pipe[k, i] = 0.0
            I[i] -= D[t, i]
            Y[i] -= D[t, i]
        if t >= warmup:
            for i in range(N):
                if I[i] > 0:
                    hold += h[i] * I[i]
                else:
                    back -= b[i] * I[i]
        # Gl. (2): Anzahl LKW
        agg = 0.0
        for i in range(N):
            agg += Y[i] * w[i]
        M = math.floor((S0 - agg) / V + 0.5)
        if M < 0:
            M = 0
        M_series[t] = M
        if M > 0:
            O = allocate(Y, M * V, mu, h, b, w, X, F, S_hat)
            for i in range(N):
                Y[i] += O[i]
                pipe[k, i] += O[i]       # Ankunft zu Beginn von t+L+1
            if t >= warmup:
                trucks += M
    P = T - warmup
    return hold / P, back / P, A * trucks / P, trucks / P, M_series


@njit(cache=True)
def simulate_full_service(D, h, b, w, L, V, A, S, warmup):
    """Unkoordinierte Base-Stock-Politik: bestellt jede Periode die Nachfrage nach,
    LKW-Anzahl = ceil(D0_t / V)."""
    T, N = D.shape
    I = S.copy()
    pipe = np.zeros((L + 1, N))
    hold = 0.0
    back = 0.0
    trucks = 0.0
    for t in range(T):
        k = t % (L + 1)
        vol = 0.0
        for i in range(N):
            I[i] += pipe[k, i]
            I[i] -= D[t, i]
            pipe[k, i] = D[t, i]          # Nachbestellung = Nachfrage
            vol += D[t, i] * w[i]
        if t >= warmup:
            for i in range(N):
                if I[i] > 0:
                    hold += h[i] * I[i]
                else:
                    back -= b[i] * I[i]
            trucks += math.ceil(vol / V - 1e-12)
    P = T - warmup
    return hold / P, back / P, A * trucks / P, trucks / P


# ---------------------------------------------------------------------------
# 4. Experiment
# ---------------------------------------------------------------------------


def run_instance(inst: Instance, runs=10, periods=10_000, warmup=500, seed=1):
    """Führt FTL- und Full-Service-Simulation aus (gemeinsame Zufallszahlen)."""
    S, G = inst.newsboy()
    S0 = float(np.sum(S * inst.w))
    X, F = inst.quantile_tables()
    low = inst.lower_bound()
    res_ftl, res_fs = [], []
    ss = np.random.SeedSequence(seed)
    for child in ss.spawn(runs):
        rng = np.random.default_rng(child)
        D = inst.sample_demand(rng, periods + warmup)
        h1, b1, tr1, m1, _ = simulate_ftl(D, inst.mu, inst.h, inst.b, inst.w, X, F,
                                          inst.L, inst.V, inst.A, S0, S.copy(), warmup)
        h2, b2, tr2, m2 = simulate_full_service(D, inst.h, inst.b, inst.w, inst.L,
                                                inst.V, inst.A, S.copy(), warmup)
        res_ftl.append((h1, b1, tr1, m1))
        res_fs.append((h2, b2, tr2, m2))
    ftl = np.array(res_ftl)
    fs = np.array(res_fs)
    C_FT = ftl[:, :3].sum(1)
    C_P_sim = fs[:, :3].sum(1)
    # C_P nach Gl. (14): Lagerkosten analytisch + simulierte LKW-Kosten
    C_P = G.sum() + fs[:, 2]
    return dict(
        LOW=low,
        C_FT=C_FT.mean(), C_FT_se=C_FT.std(ddof=1) / math.sqrt(runs),
        FT_hold=ftl[:, 0].mean(), FT_back=ftl[:, 1].mean(), FT_transport=ftl[:, 2].mean(),
        FT_trucks=ftl[:, 3].mean(),
        C_P=C_P.mean(), C_P_sim=C_P_sim.mean(),
        P_hold=fs[:, 0].mean(), P_back=fs[:, 1].mean(), P_transport=fs[:, 2].mean(),
        P_trucks=fs[:, 3].mean(),
        LOW_inventory=G.sum(), LOW_transport=inst.A * inst.ED0 / inst.V,
        dLOW=(C_FT.mean() - low) / low * 100,
        dP=(C_P.mean() - C_FT.mean()) / C_P.mean() * 100,
    )


def paper_means(N: int, seed: int = 2009) -> np.ndarray:
    """Mittlere Nachfragen wie in Abschnitt 4 beschrieben:
    ca. 1/4 große Kunden ~ U(50,80), 3/4 kleine ~ U(10,40); fest je N."""
    rng = np.random.default_rng(seed + N)
    n_large = max(1, round(N / 4))
    large = rng.uniform(50, 80, n_large)
    small = rng.uniform(10, 40, N - n_large)
    return np.concatenate([large, small])


def paper_instance(A, N, V_factor, cv, b, L=1, h=1.0) -> Instance:
    mu = paper_means(N)
    one = np.ones(N)
    inst = Instance(mu=mu, cv=cv * one, h=h * one, b=b * one, w=one.copy(),
                    L=L, V=1.0, A=A)
    inst.V = V_factor * inst.ED0
    return inst


def trace_ftl(inst: Instance, periods=60, seed=7):
    """Ausführliche Spur der FTL-Politik für wenige Perioden (für Beispiele/Plots).

    Gibt DataFrame-fähige Listen zurück: je Periode Nachfrage, Netto-Bestand,
    Inventurposition vor Bestellung, LKW-Anzahl und Bestellmengen je Artikel.
    """
    S, _ = inst.newsboy()
    S0 = float(np.sum(S * inst.w))
    X, F = inst.quantile_tables()
    rng = np.random.default_rng(seed)
    D = inst.sample_demand(rng, periods)
    N, L = inst.N, inst.L
    I = S.copy()
    Y = S.copy()
    pipe = np.zeros((L + 1, N))
    S_hat = np.zeros(N)
    rec = []
    for t in range(periods):
        k = t % (L + 1)
        arrival = pipe[k].copy()
        I += arrival
        pipe[k] = 0
        I -= D[t]
        Y -= D[t]
        Y_before = Y.copy()
        M = max(0, math.floor((S0 - float(Y @ inst.w)) / inst.V + 0.5))
        O = np.zeros(N)
        if M > 0:
            O = allocate(Y, M * inst.V, inst.mu, inst.h, inst.b, inst.w, X, F, S_hat)
            Y += O
            pipe[k] += O
        rec.append(dict(t=t + 1, M=M, D=D[t].copy(), I=I.copy(), Y=Y_before,
                        O=O, arrival=arrival,
                        hold=float(np.sum(inst.h * np.maximum(I, 0))),
                        back=float(np.sum(inst.b * np.maximum(-I, 0))),
                        aggY=float(Y_before @ inst.w)))
    return rec, S, S0

"""
Global_Functions.py
-------------------
Solver and post-processing for the clamped / simply supported Kirchhoff plate
under a half-sine pressure pulse.  Everything here is implemented from scratch
(finite differences in space, trapezoidal / Newmark average-acceleration in
time); the only outside numerical call is a sparse LU for the linear solve.

Index convention: field arrays are W[i, j] with x = i*dx, y = j*dx, and the
flattened interior vector is C-ordered (index = i*N + j).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import Global_Constants as GC


# ==========================================================================
# MATERIAL / SCALING
# ==========================================================================
def material_at_T(mat, T_C):
    """Return a copy of the material dict with E and sigma_y evaluated at T_C."""
    out = dict(mat)
    if mat["T_table_C"] is None:
        return out
    if not (mat["T_table_C"][0] <= T_C <= mat["T_table_C"][-1]):
        raise ValueError("T outside property table range")
    out["E"] = mat["E"] * np.interp(T_C, mat["T_table_C"], mat["E_ratio"])
    out["sigma_y"] = mat["sigma_y"] * np.interp(T_C, mat["T_table_C"], mat["sy_ratio"])
    return out


def plate_rigidity(E, nu, h):
    return E * h**3 / (12.0 * (1.0 - nu**2))


def omega_clamped_11(L, h, E, nu, rho):
    D = plate_rigidity(E, nu, h)
    return GC.OMEGA11_CLAMPED / L**2 * np.sqrt(D / (rho * h))


def fundamental_period(L, h, E, nu, rho, bc="clamped"):
    D = plate_rigidity(E, nu, h)
    c = GC.OMEGA11_CLAMPED if bc == "clamped" else GC.OMEGA11_SIMPLY
    return 2.0 * np.pi / (c / L**2 * np.sqrt(D / (rho * h)))


def thermal_restrained_stress(E, nu, alpha, dT):
    """Biaxial stress if a plate were rigidly fully restrained through dT.
    NOT used in the solve (assumption: stress-free); a caveat check only."""
    return E * alpha * dT / (1.0 - nu)


def kirchhoff_checks(L, h, E, nu, rho, tau, R):
    """Return the thin-plate validity indicators."""
    cs = np.sqrt(E / (2.0 * rho * (1.0 + nu)))
    return dict(L_over_h=L / h, R_over_h=R / h, tau_over_h_over_cs=tau / (h / cs))


# ==========================================================================
# DEBRIS CLOUD 
# ==========================================================================

def cloud_pulse(MP, Um, K, S, G=1.0, Q=1.0, R0=0.0, beta=1.0, eta=1.0):
    """
    Load pulse delivered to the panel by the Swift debris cloud.

    MP   : projectile mass, kg
    Um   : impact velocity, m/s
    K    : areal density ratio (bumper / projectile)
    S    : bumper-to-panel standoff, m
    G, Q : Swift hole-diameter and expansion-energy factors
    R0   : cloud radius at the bumper, m
    beta, eta : impulse factors (J = beta * eta * MP * Um)

    Returns J (N*s), tau (s), R (m).
    Requires Q*K*G**2 < 1 (forward cone); returns NaN for tau and R otherwise.
    """
    s = G * np.sqrt(Q * K)              # = Ue/Uc = sin(theta)

    # Impulse
    J = beta * eta * MP * Um

    if s >= 1:
        return J, np.nan, np.nan        # Ue >= Uc: no forward cone

    # Load duration: tau = S*(1/Umin - 1/Umax)
    tau = 2 * S * s * (1 + K * G**2) / (Um * (1 - Q * K * G**2))

    # Footprint radius: R = R0 + S*tan(theta)
    tan_theta = s / np.sqrt(1 - Q * K * G**2)
    R = R0 + S * tan_theta

    return J, tau, R


# ==========================================================================
# SPATIAL OPERATORS
# ==========================================================================
def _D2_dirichlet(N, dx):
    e = np.ones(N)
    return sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]) / dx**2


def _D4_1d(N, dx, bc):
    """1-D fourth-derivative stencil [1 -4 6 -4 1]/dx^4 with ghost-node BCs.
    clamped : w_{-1} =  w_1  -> first/last diagonal 6 -> 7
    simply  : w_{-1} = -w_1  -> first/last diagonal 6 -> 5
    """
    e = np.ones(N)
    D4 = sp.diags([e[:-2], -4 * e[:-1], 6 * e, -4 * e[:-1], e[:-2]],
                  [-2, -1, 0, 1, 2], format="lil")
    corner = 7.0 if bc == "clamped" else 5.0
    D4[0, 0] = corner
    D4[N - 1, N - 1] = corner
    return D4.tocsr() / dx**4


def build_biharmonic(N, L, bc="clamped"):
    """13-point biharmonic operator B on the N x N interior grid, dx = L/(N+1)."""
    dx = L / (N + 1)
    I = sp.identity(N, format="csr")
    D2 = _D2_dirichlet(N, dx)
    D4 = _D4_1d(N, dx, bc)
    B = sp.kron(D4, I) + 2.0 * sp.kron(D2, D2) + sp.kron(I, D4)
    return B.tocsc(), dx


# ==========================================================================
# LOAD
# ==========================================================================
def disk_footprint(N, L, R, sub=GC.SUBSAMPLE, center=None, profile="tophat"):
    """Flattened nodal weights g with  sum(g)*dx^2 = 1  for a disk load of
    radius R (centred on the plate by default).  Each node's weight is the
    cell average of the profile (sub x sub sampling), which removes most of
    the staircase error of a plain r<R mask.

    profile : "tophat"    uniform pressure inside r < R
              "parabolic" pressure proportional to 1 - r^2/R^2 (zero at r = R);
                          smooth edge, converges for very short pulses"""
    dx = L / (N + 1)
    if center is None:
        center = (L / 2, L / 2)
    xs = (np.arange(1, N + 1) * dx)[:, None, None, None]
    ys = (np.arange(1, N + 1) * dx)[None, :, None, None]
    off = ((np.arange(sub) + 0.5) / sub - 0.5) * dx
    ox = off[None, None, :, None]
    oy = off[None, None, None, :]
    r2 = (xs + ox - center[0])**2 + (ys + oy - center[1])**2
    if profile == "tophat":
        val = (r2 <= R**2).astype(float)
    elif profile == "parabolic":
        val = np.clip(1.0 - r2 / R**2, 0.0, None)
    else:
        raise ValueError(f"unknown profile: {profile}")
    frac = val.mean(axis=(2, 3))
    total = frac.sum() * dx**2
    if total <= 0:
        raise ValueError("Disk smaller than the grid: increase R or N")
    return (frac / total).ravel()


def half_sine_pulse(t, J, tau):
    """F(t) with integral J over [0, tau]."""
    return (np.pi * J / (2.0 * tau)) * np.sin(np.pi * t / tau) if 0.0 <= t <= tau else 0.0


# ==========================================================================
# STRESS RECOVERY
# ==========================================================================
def curvatures(W, dx, bc="clamped"):
    """Wxx, Wyy, Wxy on the full (N+2)x(N+2) grid from W (zero on the edge).
    Interior: central differences.  Clamped wall: one-sided 2nd-order
    w_nn = (8 w_1 - w_2)/(2 dx^2) using w=w_n=0 (tangential/mixed terms = 0).
    Simply supported wall: all curvatures vanish (w=0 and w_nn=0 there)."""
    Wxx = np.zeros_like(W); Wyy = np.zeros_like(W); Wxy = np.zeros_like(W)
    c = W[1:-1, 1:-1]
    Wxx[1:-1, 1:-1] = (W[2:, 1:-1] - 2 * c + W[:-2, 1:-1]) / dx**2
    Wyy[1:-1, 1:-1] = (W[1:-1, 2:] - 2 * c + W[1:-1, :-2]) / dx**2
    Wxy[1:-1, 1:-1] = (W[2:, 2:] - W[2:, :-2] - W[:-2, 2:] + W[:-2, :-2]) / (4 * dx**2)
    if bc == "clamped":
        k = 2 * dx**2
        Wxx[0, 1:-1] = (8 * W[1, 1:-1] - W[2, 1:-1]) / k
        Wxx[-1, 1:-1] = (8 * W[-2, 1:-1] - W[-3, 1:-1]) / k
        Wyy[1:-1, 0] = (8 * W[1:-1, 1] - W[1:-1, 2]) / k
        Wyy[1:-1, -1] = (8 * W[1:-1, -2] - W[1:-1, -3]) / k
    return Wxx, Wyy, Wxy


def surface_stress(Wxx, Wyy, Wxy, E, nu, h):
    """In-plane stresses at z = +h/2 (z = -h/2 flips sign; von Mises is the same)."""
    z = h / 2.0
    sx = -E * z / (1 - nu**2) * (Wxx + nu * Wyy)
    sy = -E * z / (1 - nu**2) * (Wyy + nu * Wxx)
    txy = -E * z / (1 + nu) * Wxy
    return sx, sy, txy


def von_mises(sx, sy, txy):
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3 * txy**2)


# ==========================================================================
# SOLVER
# ==========================================================================
class PlateSolver:
    """Kirchhoff plate on (0,L)^2, N x N interior nodes."""

    def __init__(self, N, L, h, E, nu, rho, bc="clamped"):
        self.N, self.L, self.h = N, L, h
        self.E, self.nu, self.rho, self.bc = E, nu, rho, bc
        self.D = plate_rigidity(E, nu, h)
        self.B, self.dx = build_biharmonic(N, L, bc)
        self.A = (self.D / (rho * h)) * self.B          # M^{-1} K
        self._lu = {}
        self.T1 = fundamental_period(L, h, E, nu, rho, bc)

    # ---- helpers --------------------------------------------------------
    def embed(self, w):
        W = np.zeros((self.N + 2, self.N + 2))
        W[1:-1, 1:-1] = w.reshape(self.N, self.N)
        return W

    def stress_fields(self, w):
        W = self.embed(w)
        Wxx, Wyy, Wxy = curvatures(W, self.dx, self.bc)
        sx, sy, txy = surface_stress(Wxx, Wyy, Wxy, self.E, self.nu, self.h)
        return dict(sx=sx, sy=sy, txy=txy, vm=von_mises(sx, sy, txy), W=W)

    def eigenvalues(self, k=3):
        """Smallest k natural frequencies omega [rad/s]."""
        vals = spla.eigsh(self.A, k=k, sigma=0.0, which="LM", return_eigenvectors=False)
        return np.sqrt(np.sort(vals))

    def static_solve(self, q_nodal):
        """Solve D B w = q.  q_nodal: flattened nodal pressure."""
        return spla.spsolve(self.D * self.B, q_nodal)

    def _factor(self, dt):
        key = round(dt, 18)
        if key not in self._lu:
            S = sp.identity(self.N**2, format="csc") + 0.25 * dt**2 * self.A
            self._lu[key] = spla.splu(S.tocsc())
        return self._lu[key]

    # ---- time march ----------------------------------------------------
    def march(self, force, t_end, dt, w0=None, v0=None, track_stress=True,
              track_energy=False, probe_idx=None):
        """Trapezoidal rule on (w, v):

          (I + dt^2/4 A) w^{n+1} = (I - dt^2/4 A) w^n + dt v^n + dt^2/4 (f^{n+1}+f^n)/(rho h)
          v^{n+1} = 2/dt (w^{n+1}-w^n) - v^n

        force(t) -> flattened nodal pressure [Pa] (or None for free vibration).
        Returns a dict of histories and the peak von Mises stress sigma_star."""
        nsteps = int(np.ceil(t_end / dt - 1e-12))
        dt = t_end / nsteps
        lu = self._factor(dt)
        n2 = self.N**2
        rh = self.rho * self.h
        w = np.zeros(n2) if w0 is None else w0.copy()
        v = np.zeros(n2) if v0 is None else v0.copy()
        zero = np.zeros(n2)
        f_old = (force(0.0) if force else zero) / rh

        t = np.zeros(nsteps + 1)
        wmax_t = np.zeros(nsteps + 1)
        vm_t = np.zeros(nsteps + 1)
        probe = np.zeros(nsteps + 1)
        pi = (center_index(self.N) if probe_idx is None else probe_idx)
        KE = np.zeros(nsteps + 1); PE = np.zeros(nsteps + 1); WORK = np.zeros(nsteps + 1)

        best = dict(vm=0.0, step=0, w=w.copy())

        def record(k, w, v):
            t[k] = k * dt
            wmax_t[k] = np.abs(w).max()
            probe[k] = w[pi]
            if track_stress:
                s = self.stress_fields(w)
                m = s["vm"].max()
                vm_t[k] = m
                if m > best["vm"]:
                    best.update(vm=m, step=k, w=w.copy())
            if track_energy:
                KE[k] = 0.5 * rh * self.dx**2 * (v @ v)
                PE[k] = 0.5 * self.D * self.dx**2 * (w @ (self.B @ w))

        record(0, w, v)
        for n in range(nsteps):
            f_new = (force((n + 1) * dt) if force else zero) / rh
            rhs = (w - 0.25 * dt**2 * (self.A @ w)) + dt * v + 0.25 * dt**2 * (f_new + f_old)
            w_new = lu.solve(rhs)
            v_new = 2.0 / dt * (w_new - w) - v
            if track_energy:
                WORK[n + 1] = WORK[n] + 0.5 * rh * self.dx**2 * ((f_new + f_old) @ (w_new - w))
            w, v, f_old = w_new, v_new, f_new
            record(n + 1, w, v)

        out = dict(t=t, wmax_t=wmax_t, probe=probe, w=w, v=v, dt=dt, nsteps=nsteps,
                   wmax=wmax_t.max(), KE=KE, PE=PE, WORK=WORK)
        if track_stress:
            out.update(vm_t=vm_t, sigma_star=best["vm"], t_peak=best["step"] * dt,
                       w_peak=best["w"])
            fld = self.stress_fields(best["w"])["vm"]
            ij = np.unravel_index(np.argmax(fld), fld.shape)
            out["loc_peak"] = (ij[0] * self.dx, ij[1] * self.dx)
        return out


# ==========================================================================
# HIGH-LEVEL RUNS
# ==========================================================================
def center_index(N):
    """Flat index of the plate-centre node (requires N odd)."""
    k = (N - 1) // 2          # exact centre node when N is odd, nearest otherwise
    return k * N + k


def pick_dt(tau, T1, nper_tau=GC.NPER_TAU, nper_T1=GC.NPER_T1):
    return min(tau / nper_tau, T1 / nper_T1)


def run_pulse(solver, J, tau, R, n_T1=GC.N_T1_RUN, nper_tau=GC.NPER_TAU,
              nper_T1=GC.NPER_T1, profile="tophat", **kw):
    """Half-sine pulse of impulse J [N s], duration tau, disk radius R."""
    g = disk_footprint(solver.N, solver.L, R, profile=profile)
    force = lambda t: half_sine_pulse(t, J, tau) * g
    t_end = tau + n_T1 * solver.T1
    return solver.march(force, t_end, pick_dt(tau, solver.T1, nper_tau, nper_T1), **kw)


def run_impulsive(solver, J, R, n_T1=GC.N_T1_RUN, nper_T1=GC.NPER_T1,
                  profile="tophat", **kw):
    """tau -> 0 limit:  w=0, w_t = J g/(rho h) at t=0+, free vibration after."""
    g = disk_footprint(solver.N, solver.L, R, profile=profile)
    v0 = J * g / (solver.rho * solver.h)
    return solver.march(None, n_T1 * solver.T1, solver.T1 / nper_T1, v0=v0, **kw)


def sigma_per_impulse(solver, tau, R, **kw):
    """Sigma = sigma*/J  [Pa per N s].  Valid because the plate is linear."""
    r = run_pulse(solver, 1.0, tau, R, **kw) if tau else run_impulsive(solver, 1.0, R, **kw)
    return r["sigma_star"], r


def critical_impulse(sigma_y, Sigma):
    return sigma_y / Sigma


# ==========================================================================
# VERIFICATION HELPERS
# ==========================================================================
def navier_ss_response(t, x0, y0, L, h, E, nu, rho, J, tau, R, nmodes=61, nq=48):
    """Exact (modal) simply-supported response w(x0,y0,t) to the same half-sine
    pulse on a centred uniform disk.  Odd (m,n) <= nmodes only (symmetric load)."""
    D = plate_rigidity(E, nu, h)
    m = np.arange(1, nmodes + 1, 2)
    # polar Gauss-Legendre x trapezoid quadrature of  I_mn = (1/pi R^2) int_disk phi_mn dA
    xr, wr = np.polynomial.legendre.leggauss(nq)
    r = 0.5 * R * (xr + 1); wr = 0.5 * R * wr
    nth = 4 * nq
    th = 2 * np.pi * (np.arange(nth) + 0.5) / nth
    rr, tt = np.meshgrid(r, th, indexing="ij")
    wq = (wr[:, None] * rr * (2 * np.pi / nth)).ravel()
    xp = (L / 2 + rr * np.cos(tt)).ravel(); yp = (L / 2 + rr * np.sin(tt)).ravel()
    Sx = np.sin(np.outer(m, xp) * np.pi / L); Sy = np.sin(np.outer(m, yp) * np.pi / L)
    I = (Sx * wq) @ Sy.T / (np.pi * R**2)
    M, Nn = np.meshgrid(m, m, indexing="ij")
    om = np.pi**2 * (M**2 + Nn**2) / L**2 * np.sqrt(D / (rho * h))
    Om = np.pi / tau
    A = 4.0 * I / (rho * h * L**2) * (np.pi * J / (2 * tau))
    phi0 = np.sin(M * np.pi * x0 / L) * np.sin(Nn * np.pi * y0 / L)

    t = np.atleast_1d(t)
    out = np.zeros_like(t, dtype=float)
    # state at t = tau
    xt = A / (om**2 - Om**2) * (np.sin(Om * tau) - Om / om * np.sin(om * tau))
    vt = A / (om**2 - Om**2) * (Om * np.cos(Om * tau) - Om * np.cos(om * tau))
    for k, tk in enumerate(t):
        if tk <= tau:
            q = A / (om**2 - Om**2) * (np.sin(Om * tk) - Om / om * np.sin(om * tk))
        else:
            s = tk - tau
            q = xt * np.cos(om * s) + vt / om * np.sin(om * s)
        out[k] = np.sum(q * phi0)
    return out


def manufactured(L, h, E, nu, rho, amp, omega):
    """w_m = amp (1 - cos(omega t)) sin^2(pi x/L) sin^2(pi y/L): zero ICs,
    w = w_n = 0 on all edges.  Returns (w_exact, p_forcing) callables of (X,Y,t)."""
    D = plate_rigidity(E, nu, h)
    k = 2 * np.pi / L
    s = lambda x: 0.5 - 0.5 * np.cos(k * x)
    s2 = lambda x: 0.5 * k**2 * np.cos(k * x)
    s4 = lambda x: -0.5 * k**4 * np.cos(k * x)
    T = lambda t: amp * (1 - np.cos(omega * t))
    Tpp = lambda t: amp * omega**2 * np.cos(omega * t)

    def w_ex(X, Y, t):
        return T(t) * s(X) * s(Y)

    def p(X, Y, t):
        bih = s4(X) * s(Y) + 2 * s2(X) * s2(Y) + s(X) * s4(Y)
        return rho * h * Tpp(t) * s(X) * s(Y) + D * T(t) * bih
    return w_ex, p


def interior_xy(N, L):
    dx = L / (N + 1)
    x = np.arange(1, N + 1) * dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X, Y


# ==========================================================================
# CONVERGENCE UTILITIES
# ==========================================================================
def richardson(f_coarse, f_fine, ratio=2.0, p=1.0):
    """Extrapolate to dx -> 0 assuming error ~ dx^p (p measured below: the
    clamped-wall stress converges ~ first order)."""
    return f_fine + (f_fine - f_coarse) / (ratio**p - 1.0)


def observed_order(f1, f2, f3, ratio=2.0):
    """Observed order from three successively refined values."""
    return np.log(abs((f1 - f2) / (f2 - f3))) / np.log(ratio)

import numpy as np
from scipy.linalg import expm
from functools import reduce
from dataclasses import dataclass
import warnings
import sys
from datetime import datetime

'author: Manan Jain, mananjain.research@gmail.com'

warnings.filterwarnings('ignore')


@dataclass
class PlatformNoise:
    name: str
    T1: float
    T2: float
    gate_fidelity_2q: float
    omega: float
    source: str


def _compute_optimal_time(n_probes: int, T1: float, T2: float) -> float:
    return min(T1, T2) / n_probes


def _apply_amplitude_damping(rho: np.ndarray, time: float, T1: float, n_probes: int) -> np.ndarray:
    if T1 <= 0 or np.isinf(T1):
        return rho
    p_eff = 1.0 - np.exp(-n_probes * time / T1)
    dim = rho.shape[0]
    ground = np.zeros((dim, dim), dtype=complex)
    ground[0, 0] = 1.0
    rho_out = (1.0 - p_eff) * rho + p_eff * ground
    rho_out = 0.5 * (rho_out + rho_out.conj().T)
    trace = np.trace(rho_out).real
    return rho_out / trace if trace > 1e-12 else np.eye(dim, dtype=complex) / dim


def _apply_dephasing(rho: np.ndarray, time: float, T2: float) -> np.ndarray:
    if T2 <= 0 or np.isinf(T2):
        return rho
    decay = np.exp(-time / T2)
    n = len(rho)
    for i in range(n):
        for j in range(n):
            if i != j:
                rho[i, j] *= decay
    return rho


def _compute_references(n_probes: int, time: float, omega: float, T1: float, T2: float):
    T_eff = min(T1, T2)
    sql = n_probes * (omega * time) ** 2 * np.exp(-time / T_eff)
    hl = (n_probes ** 2) * (omega * time) ** 2
    return sql, hl


def _validate_density_matrix(rho: np.ndarray, location: str = "unknown", eps: float = 1e-8) -> bool:
    if np.linalg.norm(rho - rho.conj().T) >= eps:
        raise ValueError(f"[{location}] Non-Hermitian density matrix.")
    trace = np.trace(rho).real
    if abs(trace - 1.0) >= eps:
        raise ValueError(f"[{location}] Trace = {trace:.6f}, expected 1.")
    evals = np.linalg.eigvalsh(rho)
    if np.min(evals) < -eps:
        raise ValueError(f"[{location}] Negative eigenvalue: {np.min(evals):.2e}")
    purity = np.trace(rho @ rho).real
    if not (0 < purity <= 1 + eps):
        raise ValueError(f"[{location}] Unphysical purity: {purity:.6f}")
    return True


def _aggregate_probe_environments(probe_params: list) -> tuple:
    fidelities = np.array([p['gate_fidelity'] for p in probe_params])
    weights = fidelities / fidelities.sum()
    T1_eff = float(np.dot([p['T1'] for p in probe_params], weights))
    T2_eff = float(np.dot([p['T2'] for p in probe_params], weights))
    fid_eff = float(np.mean(fidelities))
    return T1_eff, T2_eff, fid_eff


class HSOM:
    """
    Hybrid Superposition Observer Model (HSOM)

    Implements observer-probe entanglement across n_branches GHZ branches, each
    carrying a distinct relative phase. The joint density matrix is evolved under
    the probe Hamiltonian H = J_z, subjected to uncorrelated T1/T2 decoherence,
    and the Quantum Fisher Information is extracted via the Braunstein-Caves formula.

    References
    ----------
    Braunstein & Caves, PRL 72, 3439 (1994)
    Huelga et al., PRL 79, 3865 (1997)
    Demkowicz-Dobrzanski et al., Nat. Commun. 3, 1063 (2012)
    Pezzè et al., Rev. Mod. Phys. 90, 035005 (2018)
    """

    N_BRANCHES: int = 3
    PHASES: tuple = (0.0, np.pi / 4, np.pi / 2)
    FD_STEP: float = 1e-4

    def __init__(self, n_probes: int, platform: PlatformNoise):
        if n_probes < 1:
            raise ValueError("n_probes must be >= 1.")
        self.n_probes = n_probes
        self.platform = platform
        self.dim_probe = 2 ** n_probes
        self.dim_obs = self.N_BRANCHES
        self.dim_total = self.dim_probe * self.dim_obs
        self.t_meas = _compute_optimal_time(n_probes, platform.T1, platform.T2)

    def _hamiltonian(self) -> np.ndarray:
        J_z = np.zeros((self.dim_probe, self.dim_probe), dtype=complex)
        for i in range(self.n_probes):
            ops = [np.eye(2, dtype=complex)] * self.n_probes
            ops[i] = np.array([[1, 0], [0, -1]], dtype=complex)
            J_z += 0.5 * reduce(np.kron, ops)
        return J_z

    def _ghz_states(self) -> list:
        states = []
        for phi in self.PHASES:
            psi = np.zeros(self.dim_probe, dtype=complex)
            psi[0] = 1.0 / np.sqrt(2)
            psi[-1] = np.exp(1j * phi) / np.sqrt(2)
            states.append(psi)
        return states

    def _initial_state(self) -> np.ndarray:
        branches = self._ghz_states()
        psi = np.zeros(self.dim_total, dtype=complex)
        for k in range(self.N_BRANCHES):
            e_k = np.zeros(self.dim_obs, dtype=complex)
            e_k[k] = 1.0
            psi += np.kron(e_k, branches[k])
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
        _validate_density_matrix(rho, "initial_state")
        return rho

    def _unitary_evolve(self, rho: np.ndarray, H: np.ndarray, time: float) -> np.ndarray:
        U = np.kron(np.eye(self.dim_obs, dtype=complex), expm(-1j * H * time))
        rho_out = U @ rho @ U.conj().T
        _validate_density_matrix(rho_out, "after_unitary")
        return rho_out

    def _decohere(self, rho: np.ndarray, time: float) -> np.ndarray:
        rho = _apply_amplitude_damping(rho, time, self.platform.T1, self.n_probes)
        rho = _apply_dephasing(rho, time, self.platform.T2)
        _validate_density_matrix(rho, "after_decoherence")
        return rho

    def _qfi(self, rho: np.ndarray, drho: np.ndarray) -> float:
        rho = 0.5 * (rho + rho.conj().T)
        drho = 0.5 * (drho + drho.conj().T)
        evals, evecs = np.linalg.eigh(rho)
        evals = np.clip(evals, 1e-12, None)
        evals /= evals.sum()
        F = 0.0
        n = len(rho)
        for i in range(n):
            for j in range(n):
                denom = evals[i] + evals[j]
                if denom > 1e-12:
                    elem = np.vdot(evecs[:, i], drho @ evecs[:, j])
                    F += 2.0 * abs(elem) ** 2 / denom
        return max(F, 0.0)

    def compute(self, theta: float) -> dict:
        omega = self.platform.omega
        H = self._hamiltonian()
        rho_0 = self._initial_state()
        t = self.t_meas
        d = self.FD_STEP

        rho_c = self._decohere(self._unitary_evolve(rho_0, theta * omega * H, t), t)
        rho_p = self._decohere(self._unitary_evolve(rho_0, (theta + d) * omega * H, t), t)
        rho_m = self._decohere(self._unitary_evolve(rho_0, (theta - d) * omega * H, t), t)

        drho = (rho_p - rho_m) / (2.0 * d)
        F = self._qfi(rho_c, drho)

        sql, hl = _compute_references(self.n_probes, t, omega, self.platform.T1, self.platform.T2)

        return {
            'qfi': F,
            'sql': sql,
            'hl': hl,
            'sql_ratio': F / sql if sql > 0 else 0.0,
            'hl_fraction': F / hl if hl > 0 else 0.0,
            'delta_theta': 1.0 / np.sqrt(F) if F > 0 else float('inf'),
            't_opt': t,
            'T1': self.platform.T1,
            'T2': self.platform.T2,
            'n_probes': self.n_probes,
        }


def _interpret(res: dict) -> str:
    lines = []
    r = res['sql_ratio']
    if r > 1.5:
        lines.append(f"  SQL exceeded by {(r - 1) * 100:.1f}%  — quantum advantage confirmed.")
    elif r > 1.0:
        lines.append(f"  SQL exceeded by {(r - 1) * 100:.1f}%  — modest quantum advantage.")
    else:
        lines.append(f"  SQL NOT exceeded (ratio = {r:.3f}).")
    h = res['hl_fraction']
    if h > 0.5:
        lines.append(f"  HL attainment: {h * 100:.1f}%  — excellent.")
    elif h > 0.1:
        lines.append(f"  HL attainment: {h * 100:.1f}%  — moderate.")
    else:
        lines.append(f"  HL attainment: {h * 100:.1f}%  — decoherence-limited.")
    lines.append(f"  Cramér-Rao bound: Δθ ≥ {res['delta_theta']:.6e} rad")
    return "\n".join(lines)


def _save_results(res: dict, params: dict, path: str) -> bool:
    try:
        with open(path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("HSOM QUANTUM METROLOGY — RESULTS\n")
            f.write("=" * 80 + "\n")
            f.write(f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("INPUT PARAMETERS\n" + "-" * 80 + "\n")
            for k, v in params.items():
                f.write(f"  {k}: {v}\n")
            f.write("\nRESULTS\n" + "-" * 80 + "\n")
            f.write(f"  QFI (HSOM)        : {res['qfi']:.6e}\n")
            f.write(f"  SQL reference     : {res['sql']:.6e}\n")
            f.write(f"  Heisenberg limit  : {res['hl']:.6e}\n")
            f.write(f"  SQL ratio         : {res['sql_ratio']:.4f}\n")
            f.write(f"  HL fraction       : {res['hl_fraction'] * 100:.2f}%\n")
            f.write(f"  t_opt             : {res['t_opt']:.6e} s\n")
            f.write(f"  T1                : {res['T1']:.6e} s\n")
            f.write(f"  T2                : {res['T2']:.6e} s\n")
            f.write(f"  Δθ (CRB)          : {res['delta_theta']:.6e} rad\n")
            f.write("\nINTERPRETATION\n" + "-" * 80 + "\n")
            f.write(_interpret(res) + "\n")
            f.write("=" * 80 + "\n")
        return True
    except Exception as e:
        print(f"  Error saving: {e}")
        return False


def _get(prompt: str, default=None, cast=str, lo=None, hi=None):
    while True:
        try:
            suffix = f" (default={default})" if default is not None else ""
            raw = input(f"{prompt}{suffix}: ").strip()
            if raw == "" and default is not None:
                return cast(default)
            if raw == "":
                print("  Input required.")
                continue
            val = cast(raw)
            if lo is not None and val < lo:
                print(f"  Must be >= {lo}.")
                continue
            if hi is not None and val > hi:
                print(f"  Must be <= {hi}.")
                continue
            return val
        except ValueError:
            print(f"  Expected {cast.__name__}.")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)


def _print_header():
    print()
    print("╔" + "═" * 78 + "╗")
    print("║" + "  HSOM QUANTUM METROLOGY CALCULATOR".center(78) + "║")
    print("╚" + "═" * 78 + "╝")
    print()


def run():
    _print_header()

    while True:
        print("=" * 80)
        print("SELECT INPUT MODE")
        print("  1. Single platform")
        print("  2. Multi-probe (fidelity-weighted aggregation)")
        print("=" * 80)
        mode = _get("Mode", default=1, cast=int, lo=1, hi=2)
        print()

        if mode == 1:
            name = _get("Platform name")
            n_qubits = _get("Number of qubits ", cast=int, lo=1, hi=100)
            T1 = _get("T1 (s)", cast=float, lo=1e-14)
            T2 = _get("T2 (s)", cast=float, lo=1e-14)
            fid = _get("2-qubit gate fidelity [0–1]", cast=float, lo=0.0, hi=1.0)
            omega = _get("Sensing frequency ω (rad/s)", default=1.0, cast=float, lo=1e-14)
            theta = _get("Parameter θ to estimate", default=0.1, cast=float)
            notes = _get("Source / notes", default="")

            platform = PlatformNoise(
                name=name, T1=T1, T2=T2,
                gate_fidelity_2q=fid, omega=omega, source=notes
            )
            params = dict(mode="single", platform=name, n_qubits=n_qubits,
                          T1=T1, T2=T2, gate_fidelity=fid, omega=omega, theta=theta)
            calc = HSOM(n_qubits, platform)

        else:
            name = _get("Platform name", default="Multi-Probe System")
            n_probes = _get("Number of probes ", default=3, cast=int, lo=2, hi=100)
            probe_list = []
            for i in range(n_probes):
                print(f"\n  Probe {i + 1}")
                probe_list.append({
                    'T1': _get(f"    T1 (s)", cast=float, lo=1e-14),
                    'T2': _get(f"    T2 (s)", cast=float, lo=1e-14),
                    'gate_fidelity': _get(f"    Gate fidelity", cast=float, lo=0.0, hi=1.0),
                })
            omega = _get("\nSensing frequency ω (rad/s)", default=1.0, cast=float, lo=1e-141)
            theta = _get("Parameter θ to estimate", default=0.1, cast=float)
            notes = _get("Source / notes", default="")

            T1_eff, T2_eff, fid_eff = _aggregate_probe_environments(probe_list)
            platform = PlatformNoise(
                name=name, T1=T1_eff, T2=T2_eff,
                gate_fidelity_2q=fid_eff, omega=omega, source=notes
            )
            params = dict(mode="multi_probe", platform=name, n_probes=n_probes,
                          T1_eff=T1_eff, T2_eff=T2_eff, fid_eff=fid_eff,
                          omega=omega, theta=theta)
            calc = HSOM(n_probes, platform)

        print()
        print("=" * 80)
        print("COMPUTING...")
        print("=" * 80)

        try:
            res = calc.compute(theta)

            print(f"\n  Platform          : {platform.name}")
            print(f"  Qubits            : {calc.n_probes}")
            print()
            print(f"  T1                : {res['T1']:.6e} s")
            print(f"  T2                : {res['T2']:.6e} s")
            print(f"  t_opt             : {res['t_opt']:.6e} s")
            print()
            print(f"  QFI (HSOM)        : {res['qfi']:.6e}")
            print(f"  SQL reference     : {res['sql']:.6e}")
            print(f"  Heisenberg limit  : {res['hl']:.6e}")
            print()
            print(f"  SQL ratio         : {res['sql_ratio']:.4f}")
            print(f"  HL fraction       : {res['hl_fraction'] * 100:.2f}%")
            print()
            print(_interpret(res))
            print()

            if _get("Save to file? (y/n)", default='n').lower() in ('y', 'yes'):
                path = _get("Filename", default='hsom_results.txt')
                if _save_results(res, params, path):
                    print(f"  Saved to: {path}")

        except Exception as exc:
            print(f"\n  Computation error: {exc}")

        if _get("\nRun another calculation? (y/n)", default='n').lower() not in ('y', 'yes'):
            break
        print()

    print("\nDone.\n")


if __name__ == "__main__":
    run()

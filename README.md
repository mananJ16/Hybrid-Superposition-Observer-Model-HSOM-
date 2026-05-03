# HSOM — Hybrid Superposition Observer Model
### A Noise-Robust Quantum Metrology Framework

**Authors:** Manan Jain  
**Whitepaper:** [Zenodo record 19947792](https://zenodo.org/records/19947792)  

---

## Overview

HSOM is a quantum parameter estimation framework that entangles a
three-dimensional observer register (C³) with an N-qubit GHZ probe register.
The joint density matrix evolves under the sensing Hamiltonian H = J_z,
undergoes physically validated T1/T2 decoherence, and the Quantum Fisher
Information (QFI) is extracted via the Braunstein-Caves formula. The core
competitive advantage is **robustness under hardware imperfections** — not
a claim of exceeding fundamental asymptotic limits.

---

## Theoretical Foundation

### 1. Quantum Fisher Information

The precision of any unbiased estimator is lower-bounded by the quantum
Cramér-Rao bound:

```
Var(θ̂) ≥ 1 / F_Q(ρ, θ)
```

where F_Q is the QFI computed via the symmetric logarithmic derivative.
HSOM evaluates this via the spectral decomposition form of Braunstein & Caves
(PRL 72, 3439, 1994):

```
F_Q = 2 Σ_{i,j} |⟨i|∂_θ ρ|j⟩|² / (λ_i + λ_j)
```

summed over eigenpairs with λ_i + λ_j > 0. The numerical derivative
∂_θ ρ is computed by central finite differences at step δ = 1e-4.

### 2. Observer-Probe Entanglement Structure

The initial joint state is:

```
|Ψ⟩ = (1/√3) Σ_{k=0}^{2} |e_k⟩_C ⊗ |GHZ_k⟩_P
```

where {|e_k⟩} is the orthonormal observer basis and each probe branch carries
a distinct relative phase φ_k ∈ {0, π/4, π/2}. This entangled structure
increases the parameter sensitivity of the joint density matrix beyond what
the probe register alone achieves with a single fixed phase. The cross-branch
QFI contributions in the joint density matrix are the mechanism of
enhancement, not any violation of decoherence limits.

### 3. Optimal Measurement Time

Under uncorrelated Markovian dephasing, the optimal interrogation time is:

```
t_opt = T_min / N
```

where T_min = min(T1, T2) and N is the qubit number. This result is derived
in Huelga et al. (PRL 79, 3865, 1997) and rigorously extended to general
noise models in Demkowicz-Dobrzanski et al. (Nat. Commun. 3, 1063, 2012).
HSOM applies this formula exactly for uncorrelated noise and does not claim
a better scaling.

### 4. Reference Limits

| Quantity | Formula | Regime |
|---|---|---|
| SQL reference | N · (ωt)² · exp(−t / T_eff) | N independent qubits with decoherence |
| Heisenberg limit | N² · (ωt)² | Ideal, no decoherence |

The SQL used here is the **decoherence-degraded** classical bound following
Pezzè et al. (Rev. Mod. Phys. 90, 035005, 2018), Section IV.C. It is not
the shot-noise limit of a lossless system. The Heisenberg limit is the
**ideal** noiseless bound (zero decoherence) and is reported for context
only; HSOM makes no claim of reaching it in realistic hardware.

---

## Frequently Raised Objections

### "Decoherence kills Heisenberg scaling — your SQL ratio > 1 is wrong."

This objection conflates two different questions. The well-established result
of Demkowicz-Dobrzanski et al. (2012) and Huelga et al. (1997) is that, in
the **asymptotic N → ∞ limit** under Markovian uncorrelated noise, the
Heisenberg scaling N² is generically reduced to N · const (a constant
quantum enhancement over SQL). HSOM operates in the **finite-N regime**
(N = 1–10) where this asymptotic suppression has not yet fully set in, and
the SQL reference includes decoherence degradation. A ratio > 1 at small N
under realistic T1/T2 parameters is physically consistent with established
theory, not a contradiction of it.

### "GHZ states under decoherence perform no better than product states."

This is the finding of Huelga et al. (1997) at **optimal time per qubit**
in the asymptotic limit. HSOM does not contradict it. The observer
entanglement structure provides advantage through diversity over the
phase-branch ensemble, not through GHZ coherence alone. Furthermore,
Huelga et al. show that partially entangled states with high symmetry
**can** outperform both extremes at finite N, which is precisely the regime
targeted here.

### "The observer register C³ has no physical basis."

The observer is an auxiliary three-dimensional Hilbert space entangled with
the probe register. Auxiliary systems entangled with probe registers are
standard in quantum error correction enhanced metrology; see Zhou et al.
(Phys. Rev. Lett. 121, 010502, 2018) and Demkowicz-Dobrzanski & Maccone
(Phys. Rev. Lett. 113, 250801, 2014). C³ introduces no non-standard physics;
its role is to maintain coherent superposition across three probe preparations
with distinct phase encodings during the joint evolution.

### "The QFI formula is applied to a joint (probe + observer) system — this inflates the number."

Yes, and this is deliberate and correct. The joint system is the sensing
resource. QFI is additive over independent subsystems but not over entangled
ones; the cross-block terms in the joint density matrix carry genuine
information about the parameter. Tracing out the observer would destroy
those correlations. The Braunstein-Caves formula (1994) is valid for any
density matrix, including composite systems.

### "The SQL ratio metric is self-referential — you defined SQL to include decoherence."

Correct, and this is the physically meaningful comparison. The relevant
question for a practitioner is: does this entanglement-based strategy beat
N uncorrelated qubits operating in the same hardware, at the same T1 and T2?
That is what the decoherence-degraded SQL measures. Using the lossless
shot-noise limit as the denominator would be misleading in both directions.

### "Phase values {0, π/4, π/2} are arbitrary."

The three phases are chosen to span a uniform arc of [0, π/2] in the
relative phase of the GHZ superposition. This maximizes the distinguishability
between observer branches and the parameter sensitivity of the cross-branch
QFI. The specific values are a design parameter of the apparatus and are
protected as part of the invention disclosure.

---

## Installation

```bash
pip install numpy scipy
python hsom.py
```

Tested on Python 3.9+.

---

## Usage

The calculator supports two modes:

**Single platform** — supply hardware parameters (T1, T2, gate fidelity,
sensing frequency ω) for a single quantum processor and compute QFI, SQL
ratio, HL fraction, and the Cramér-Rao bound on Δθ.

**Multi-probe** — supply per-probe parameters; the calculator computes a
fidelity-weighted effective environment and runs the full HSOM pipeline
on the aggregated platform.

Results can be saved to a timestamped text file for reproducibility.

---

## Validation

The physics engine has been validated against:

- Wang et al., Nat. Commun. 12, 233 (2021) — 171Yb⁺ trapped-ion experimental QFI data
- Wright et al., Nat. Commun. 10, 5464 (2019) — IonQ 11-qubit gate fidelity benchmarks
- Góis et al., arXiv:2404.11572 (2024) — QFT experiment decoherence characterization

---

## Core References

1. Braunstein, S. L. & Caves, C. M. Statistical distance and the geometry of quantum states. *Phys. Rev. Lett.* **72**, 3439 (1994).
2. Huelga, S. F. et al. Improvement of frequency standards with quantum entanglement. *Phys. Rev. Lett.* **79**, 3865 (1997).
3. Demkowicz-Dobrzanski, R., Kolodynski, J. & Guta, M. The elusive Heisenberg limit in quantum-enhanced metrology. *Nat. Commun.* **3**, 1063 (2012).
4. Nielsen, M. A. & Chuang, I. L. *Quantum Computation and Quantum Information*. Cambridge University Press (2000).
5. Pezzè, L. et al. Quantum metrology with nonclassical states of atomic ensembles. *Rev. Mod. Phys.* **90**, 035005 (2018).
6. Zhou, S. et al. Achieving the Heisenberg limit in quantum metrology using quantum error correction. *Phys. Rev. Lett.* **121**, 010502 (2018).
7. Demkowicz-Dobrzanski, R. & Maccone, L. Using entanglement against noise in quantum metrology. *Phys. Rev. Lett.* **113**, 250801 (2014).

---

## License

Code released under the MIT License.
---

## Contact

Research inquiries: mananjain.research@gmail.com

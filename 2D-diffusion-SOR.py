"""
SOR secondo l'implementazione pratica degli appunti.

Coefficienti normalizzati:
  den = Sigma_a + 2 D / hx^2 + 2 D / hy^2
  W = E = (D / hx^2) / den
  S = N = (D / hy^2) / den
  q = Q / den.

Sweep SOR:
  phi_ij <- (1-omega) phi_ij + omega *
            [W phi_(i-1,j) + E phi_(i+1,j)
             + S phi_(i,j-1) + N phi_(i,j+1) + q_ij].

Aggiornando phi in place, con i che cresce e poi j che cresce:
  - phi_(i-1,j) e phi_(i,j-1) sono gia' del nuovo sweep;
  - phi_(i+1,j) e phi_(i,j+1) sono ancora del vecchio sweep.

Per omega = 1 si ritrova il Gauss-Seidel.
La soluzione diretta compare soltanto come riferimento per misurare l'errore.

Esempio di come runnare da terminale:
  python sor_appunti.py --N 16 --omega 1.3 --tol 1e-10
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def coefficienti(Q, hx, hy, D, Sigma_a):
    """Costruisce W, E, S, N, q con le formule da teoria.
    Del tutto simile al caso diffusione 2D/3D con Jacobi."""
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2:
        raise ValueError("Q deve essere una matrice 2D sugli interni.")
    if hx <= 0.0 or hy <= 0.0 or D <= 0.0 or Sigma_a < 0.0:
        raise ValueError("Servono hx, hy, D > 0 e Sigma_a >= 0.")

    den = Sigma_a + 2.0 * D / hx**2 + 2.0 * D / hy**2
    if den <= 0.0:
        raise ValueError("Il coefficiente diagonale normalizzante deve essere > 0.")

    forma = Q.shape
    W = np.full(forma, (D / hx**2) / den)
    E = W.copy()
    S = np.full(forma, (D / hy**2) / den)
    N = S.copy()
    q = Q / den
    return W, E, S, N, q


def sweep_sor(phi, W, E, S, N, q, omega):
    """Esegue un solo sweep della formula componente per componente di p. 107."""
    nx, ny = q.shape
    if phi.shape != (nx + 2, ny + 2):
        raise ValueError("phi deve contenere gli interni e un bordo di zeri.")

    # Gli array dei coefficienti usano gli indici interni [i-1, j-1].
    # phi, invece, include il bordo: il nodo interno (i, j) degli appunti
    # corrisponde qui a phi[i, j], con i = 1..nx e j = 1..ny.
    for i in range(1, nx + 1):
        for j in range(1, ny + 1):
            a = i - 1
            b = j - 1

            # Qui sta tutta l'implementazione pratica di p. 107.
            # Grazie all'aggiornamento in place:
            # phi[i-1, j] e phi[i, j-1] sono gia' aggiornati;
            # phi[i+1, j] e phi[i, j+1] sono ancora vecchi.
            phi_gs = (
                W[a, b] * phi[i - 1, j]
                + E[a, b] * phi[i + 1, j]
                + S[a, b] * phi[i, j - 1]
                + N[a, b] * phi[i, j + 1]
                + q[a, b]
            )
            phi[i, j] = (1.0 - omega) * phi[i, j] + omega * phi_gs


def applica_operatore(phi, hx, hy, D, Sigma_a):
    """Applica l'operatore di diffusione fisico agli interni, bordi inclusi in phi."""
    cx = D / hx**2
    cy = D / hy**2
    u = phi[1:-1, 1:-1]
    return (
        (2.0 * cx + 2.0 * cy + Sigma_a) * u
        - cx * (phi[:-2, 1:-1] + phi[2:, 1:-1])
        - cy * (phi[1:-1, :-2] + phi[1:-1, 2:])
    )


def sor(Q, hx, hy, D, Sigma_a, omega=1.3, tol=1e-10,
                max_iter=50000, phi0=None):
    """Risolve la diffusione 2D con il solo sweep SOR degli appunti."""
    Q = np.asarray(Q, dtype=float)
    if not 0.0 < omega < 2.0:
        raise ValueError("In questo script serve 0 < omega < 2.")
    if tol <= 0.0 or max_iter < 1:
        raise ValueError("Servono tol > 0 e max_iter >= 1.")

    nx, ny = Q.shape
    phi = np.zeros((nx + 2, ny + 2), dtype=float)
    if phi0 is not None:
        phi0 = np.asarray(phi0, dtype=float)
        if phi0.shape == Q.shape:
            phi[1:-1, 1:-1] = phi0
        elif phi0.shape == phi.shape:
            phi[:] = phi0
            # Le condizioni di Dirichlet omogenee restano fisse.
            phi[0, :] = 0.0
            phi[-1, :] = 0.0
            phi[:, 0] = 0.0
            phi[:, -1] = 0.0
        else:
            raise ValueError("phi0 ha una forma non compatibile con Q.")

    W, E, S, N, q = coefficienti(Q, hx, hy, D, Sigma_a)
    scala = max(1.0, float(np.max(np.abs(Q))))

    def residuo_corrente():
        r = applica_operatore(phi, hx, hy, D, Sigma_a) - Q
        return float(np.max(np.abs(r)))

    residuo = residuo_corrente()
    residui = [residuo]
    convergente = residuo <= tol * scala
    iterazioni = 0

    for k in range(1, max_iter + 1):
        if convergente:
            break
        sweep_sor(phi, W, E, S, N, q, omega)
        residuo = residuo_corrente()
        residui.append(residuo)
        iterazioni = k
        convergente = residuo <= tol * scala

    return {
        "phi": phi,
        "iterazioni": iterazioni,
        "convergente": convergente,
        "residui": np.asarray(residui),
        "soglia": tol * scala,
        "coefficienti": (W, E, S, N, q),
    }


def matrice_densa_riferimento(nx, ny, hx, hy, D, Sigma_a):
    """Matrice densa usata soltanto per verificare stencil e soluzione."""
    cx = D / hx**2
    cy = D / hy**2
    Tx = (np.diag(2.0 * cx * np.ones(nx))
          + np.diag(-cx * np.ones(nx - 1), 1)
          + np.diag(-cx * np.ones(nx - 1), -1))
    Ty = (np.diag(2.0 * cy * np.ones(ny))
          + np.diag(-cy * np.ones(ny - 1), 1)
          + np.diag(-cy * np.ones(ny - 1), -1))
    return (np.kron(Tx, np.eye(ny))
            + np.kron(np.eye(nx), Ty)
            + Sigma_a * np.eye(nx * ny))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=16)
    parser.add_argument("--D", type=float, default=1.0)
    parser.add_argument("--Sigma-a", type=float, default=0.5)
    parser.add_argument("--omega", type=float, default=1.3)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=50000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.N < 1:
        raise ValueError("Servono N >= 1.")

    N = args.N
    hx = hy = 1.0 / (N + 1)
    coordinata = np.arange(1, N + 1) * hx
    X, Y = np.meshgrid(coordinata, coordinata, indexing="ij")

    # Sorgente 
    Q = (1.0 + X * Y
         + np.exp(-((X - 0.3)**2 + (Y - 0.65)**2) / 0.02)
         + 0.1 * np.cos(5.0 * X - 3.0 * Y))

    A = matrice_densa_riferimento(N, N, hx, hy, args.D, args.Sigma_a)

    # Controllo indipendente fra lo stencil usato per il residuo e A.
    v = np.linspace(-1.0, 1.0, N * N)
    phi_test = np.pad(v.reshape(N, N), 1)
    errore_stencil = float(np.max(np.abs(
        applica_operatore(phi_test, hx, hy, args.D, args.Sigma_a).reshape(-1)
        - A @ v
    )))
    if errore_stencil > 1e-10:
        raise RuntimeError("Lo stencil non coincide con la matrice di riferimento.")

    risultato = sor(
        Q, hx, hy, args.D, args.Sigma_a,
        omega=args.omega, tol=args.tol, max_iter=args.max_iter,
    )

    # Riferimento diretto: non viene mai usato dentro le iterazioni SOR.
    phi_riferimento = np.linalg.solve(A, Q.reshape(-1)).reshape(N, N)
    errore = float(np.max(np.abs(
        risultato["phi"][1:-1, 1:-1] - phi_riferimento
    )))
    W, E, S, Ncoef, q = risultato["coefficienti"]

    print("SOR SECONDO GLI APPUNTI (p. 107)")
    print(f"Griglia interna: {N} x {N}; hx = hy = {hx:.6g}")
    print(f"W = E = {W[0, 0]:.10f}; S = N = {S[0, 0]:.10f}")
    print(f"omega = {args.omega:.6f}")
    print(f"Controllo stencil: {errore_stencil:.3e}")
    print(f"Convergente: {risultato['convergente']}")
    print(f"Iterazioni: {risultato['iterazioni']}")
    print(f"Residuo infinito finale: {risultato['residui'][-1]:.3e}")
    print(f"Soglia di arresto: {risultato['soglia']:.3e}")
    print(f"Errore infinito rispetto al riferimento: {errore:.3e}")

    if not args.no_plot:
        residui = risultato["residui"]
        k = np.arange(len(residui))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(k, residui, label="SOR degli appunti")
        ax.axhline(risultato["soglia"], color="gray", linestyle="--",
                   label="soglia di arresto")
        ax.set_xlabel("sweep k")
        ax.set_ylabel(r"$\|A\phi_k-Q\|_\infty$")
        ax.set_title(f"SOR a punti, $\\omega={args.omega}$")
        ax.grid(True, which="both")
        ax.legend()
        fig.tight_layout()
        destinazione = Path(__file__).resolve().with_name(
            "sor_appunti_convergenza.png")
        fig.savefig(destinazione, dpi=150)
        plt.show()


if __name__ == "__main__":
    main()
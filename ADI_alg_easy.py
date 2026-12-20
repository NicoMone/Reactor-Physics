"""
Metodo ADI per il sistema A phi = s, con A = H + V + Sigma.

Il file di input e' un archivio NumPy .npz contenente:
    H, V, Sigma : matrici n x n (Sigma puo' anche essere un vettore diagonale)
    s           : vettore del termine noto, lunghezza n
    A           : facoltativa; se presente deve essere H + V + Sigma

Esempi:
    python adi_matrice_input.py --crea-esempio
    python adi_matrice_input.py --input adi_input.npz --omega 1.0

In questa applicazione giocattolo np.linalg.solve e' usato solo per i sistemi
lineari densi dei due semi-passi e per la soluzione di riferimento. Non viene
usato alcun solver iterativo gia' pronto. Nell'applicazione 2D successiva i
semi-passi sono invece risolti con Thomas scritto esplicitamente.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def crea_esempio(percorso):
    """Crea un piccolo problema 2D separabile da usare come input di prova."""
    nx, ny = 3, 2
    D = 1.0
    Sigma_a = 0.4
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)

    Tx = (np.diag(2.0 * D / hx**2 * np.ones(nx))
          + np.diag(-D / hx**2 * np.ones(nx - 1), 1)
          + np.diag(-D / hx**2 * np.ones(nx - 1), -1))
    Ty = (np.diag(2.0 * D / hy**2 * np.ones(ny))
          + np.diag(-D / hy**2 * np.ones(ny - 1), 1)
          + np.diag(-D / hy**2 * np.ones(ny - 1), -1))

    # Ordinamento con l'indice x piu' veloce: H e' a blocchi tridiagonali,
    # V e' una matrice a banda.
    H = np.kron(np.eye(ny), Tx)
    V = np.kron(Ty, np.eye(nx))
    Sigma = Sigma_a * np.eye(nx * ny)
    A = H + V + Sigma
    s = np.linspace(1.0, 2.0, nx * ny)

    np.savez(percorso, H=H, V=V, Sigma=Sigma, s=s, A=A)


def carica_input(percorso):
    """Legge e controlla H, V, Sigma, s e, se presente, A."""
    with np.load(percorso) as dati:
        H = np.asarray(dati["H"], dtype=float)
        V = np.asarray(dati["V"], dtype=float)
        Sigma = np.asarray(dati["Sigma"], dtype=float)
        s = np.asarray(dati["s"], dtype=float).reshape(-1)
        A = (np.asarray(dati["A"], dtype=float)
             if "A" in dati.files else None)

    n = s.size
    for nome, M in (("H", H), ("V", V), ("Sigma", Sigma)):
        if M.ndim == 1 and nome == "Sigma":
            M = np.diag(M)
            if nome == "Sigma":
                Sigma = M
        if M.shape != (n, n):
            raise ValueError(f"{nome} deve avere shape {(n, n)}; trovata {M.shape}.")

    if A is None:
        A = H + V + Sigma
    if A.shape != (n, n):
        raise ValueError("A non ha le dimensioni attese.")
    if not np.allclose(A, H + V + Sigma):
        raise ValueError("La matrice A in input non e' uguale a H + V + Sigma.")

    return H, V, Sigma, s, A


def matrici_adi(H, V, Sigma, s, omega):
    """Costruisce J_omega e Q senza calcolare inverse esplicite.

    M_H = H + Sigma/2 + omega I,  
    N_H = omega I - V - Sigma/2,
    M_V = V + Sigma/2 + omega I,  
    N_V = omega I - H - Sigma/2.

    phi_half = M_H^-1 (N_H phi + s) =
             = M_H^-1 N_H phi + shat_H
    phi_new  = M_V^-1 (N_V phi_half + s) =
             = M_V^-1 N_V phi_half + shat_V

    Quindi J = M_V^-1 N_V M_H^-1 N_H e
           Q = M_V^-1 (N_V shat_H + s).
    """
    if omega <= 0.0:
        raise ValueError("omega deve essere positivo.")

    n = s.size
    I = np.eye(n)
    M_H = H + 0.5 * Sigma + omega * I
    M_V = V + 0.5 * Sigma + omega * I
    N_H = omega * I - V - 0.5 * Sigma
    N_V = omega * I - H - 0.5 * Sigma

    X_H = np.linalg.solve(M_H, N_H)       # M_H^-1 N_H
    shat_H = np.linalg.solve(M_H, s)      # termine noto del primo semi-passo
    J = np.linalg.solve(M_V, N_V @ X_H)
    Q = np.linalg.solve(M_V, N_V @ shat_H + s)

    return J, Q, M_H, M_V, N_H, N_V


def adi(H, V, Sigma, s, A, omega, tol=1e-10, max_iter=1000):
    """Applica i due semi-passi ADI e misura residuo ed errore veri."""
    J, Q, M_H, M_V, N_H, N_V = matrici_adi(H, V, Sigma, s, omega)
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    phi_riferimento = np.linalg.solve(A, s)

    # Controllo del punto fisso: deve essere phi = J phi + Q.
    coerenza_punto_fisso = float(np.max(np.abs(
        J @ phi_riferimento + Q - phi_riferimento)))

    phi = np.zeros_like(s)
    residui = []
    errori = []
    scala = max(1.0, float(np.max(np.abs(s))))
    controllo_primo_passo = None

    for k in range(1, max_iter + 1):
        phi_old = phi

        phi_half = np.linalg.solve(M_H, N_H @ phi_old + s)
        phi_new = np.linalg.solve(M_V, N_V @ phi_half + s)

        if k == 1:
            controllo_primo_passo = float(np.max(np.abs(
                phi_new - (J @ phi_old + Q))))

        # Residuo del sistema originale, non del sistema ai punti fissi.
        res = float(np.max(np.abs(A @ phi_new - s)))
        err = float(np.max(np.abs(phi_new - phi_riferimento)))
        residui.append(res)
        errori.append(err)
        phi = phi_new

        if res <= tol * scala:
            break
    else:
        print(f"Attenzione: max_iter raggiunto, residuo = {residui[-1]:.3e}")

    return {
        "phi": phi,
        "iterazioni": k,
        "rho": rho,
        "residui": np.asarray(residui),
        "errori": np.asarray(errori),
        "phi_riferimento": phi_riferimento,
        "coerenza_punto_fisso": coerenza_punto_fisso,
        "controllo_primo_passo": controllo_primo_passo,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="adi_input.npz",
                        help="archivio .npz con H, V, Sigma e s")
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--crea-esempio", action="store_true",
                        help="scrive un file di input di prova prima di eseguirlo")
    args = parser.parse_args()

    if args.crea_esempio or not os.path.exists(args.input):
        crea_esempio(args.input)
        print(f"Creato il file di esempio: {args.input}")

    H, V, Sigma, s, A = carica_input(args.input)
    risultato = adi(H, V, Sigma, s, A, args.omega,
                    tol=args.tol, max_iter=args.max_iter)

    print(f"Dimensione del sistema: {s.size}")
    print(f"omega = {args.omega:.6g}")
    print(f"rho(J_omega) = {risultato['rho']:.6f}")
    print(f"Coerenza del punto fisso = {risultato['coerenza_punto_fisso']:.3e}")
    print(f"Semi-passi contro J phi + Q = {risultato['controllo_primo_passo']:.3e}")
    print(f"Iterazioni = {risultato['iterazioni']}")
    print(f"Residuo finale ||A phi - s||_inf = {risultato['residui'][-1]:.3e}")
    print(f"Errore finale contro solve(A, s) = {risultato['errori'][-1]:.3e}")

    if risultato["rho"] >= 1.0:
        print("Attenzione: rho(J_omega) >= 1; questo input/omega non converge.")

    k = np.arange(1, len(risultato["residui"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.semilogy(k, risultato["residui"], "o-", label="residuo ||A phi - s||_inf")
    plt.semilogy(k, risultato["errori"], "s-", label="errore contro la soluzione diretta")
    plt.axhline(args.tol * max(1.0, float(np.max(np.abs(s)))),
                color="gray", linestyle="--", label="soglia sul residuo")
    plt.xlabel("iterazione m")
    plt.ylabel("norma infinito")
    plt.title(f"ADI con matrice in input (rho = {risultato['rho']:.3f})")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("adi_matrice_convergenza.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
"""
CONJUGATE GRADIENT per A x = b, con A simmetrica definita positiva.

Script dedicato soltanto al gradiente coniugato. Riferimento: PDF, capitolo
11, pp. 126-129.

Algoritmo:
  r = b - A x,       p = r
  alpha = (p^T r)/(p^T A p)
  x_new = x + alpha p
  r_new = r - alpha A p
  beta = -(r_new^T A p)/(p^T A p)
  p_new = r_new + beta p

Attenzione al refuso del Listing a p. 128: con p_new = r_new + beta p serve
il segno MENO in beta. In aritmetica esatta vale anche
  beta = (r_new^T r_new)/(r^T r),
qui calcolata come beta_standard per controllo.

Proprieta' controllate dal programma:
  - residui mutualmente ortogonali;
  - direzioni mutualmente A-coniugate: p_i^T A p_j = 0 per i != j;
  - equivalenza delle due formule di beta;
  - errore in norma A e relativo limite teorico.

Il residuo euclideo non e' garantito monotono nel CG: e' l'errore in norma A
a essere minimizzato sul sottospazio di Krylov corrente.

Convenzione: r = b-Ax serve all'algoritmo, mentre il criterio di arresto usa
il residuo vero A x-b. La soluzione diretta e' soltanto un riferimento.

Esempio:
  python conjugate_gradient.py --N 16 --tol 1e-9
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def conjugate_gradient(matvec, b, x0=None, tol=1e-9, max_iter=50000,
                       riferimento=None):
    """Applica il gradiente coniugato e restituisce soluzione e diagnostica."""
    b = np.asarray(b, dtype=float)
    x = (np.zeros_like(b) if x0 is None
         else np.array(x0, dtype=float, copy=True))
    r = b - matvec(x)
    p = r.copy()
    scala = max(1.0, float(np.linalg.norm(b, 2)))

    storia = {nome: [] for nome in (
        "residuo_vero", "residuo_ricorsivo", "F",
        "errore_inf", "errore_A", "gap_F")}
    alphas, betas, betas_standard = [], [], []
    residual_vectors = [r.copy()]
    direction_vectors = []

    def registra(x_corrente, r_corrente):
        """Misure diagnostiche, separate dall'avanzamento dell'algoritmo."""
        Ax = matvec(x_corrente)
        residuo_vero = Ax - b
        F = 0.5 * float(x_corrente @ Ax) - float(b @ x_corrente)
        storia["residuo_vero"].append(float(np.linalg.norm(residuo_vero, 2)))
        storia["residuo_ricorsivo"].append(float(np.linalg.norm(r_corrente, 2)))
        storia["F"].append(F)

        if riferimento is not None:
            errore = riferimento - x_corrente
            A_errore = matvec(errore)
            norma_A2 = float(errore @ A_errore)
            storia["errore_inf"].append(float(np.max(np.abs(errore))))
            storia["errore_A"].append(float(np.sqrt(max(0.0, norma_A2))))
            storia["gap_F"].append(0.5 * max(0.0, norma_A2))

        return storia["residuo_vero"][-1]

    residuo = registra(x, r)
    convergente = residuo <= tol * scala
    iterazioni = 0

    for k in range(1, max_iter + 1):
        if convergente:
            break

        direction_vectors.append(p.copy())
        Ap = matvec(p)
        denominatore = float(p @ Ap)
        if denominatore <= 0.0 or not np.isfinite(denominatore):
            raise np.linalg.LinAlgError(
                "p^T A p non positivo: A non sembra definita positiva.")

        alpha = float(p @ r) / denominatore
        x = x + alpha * p
        r_new = r - alpha * Ap
        alphas.append(alpha)
        residual_vectors.append(r_new.copy())

        residuo = registra(x, r_new)
        iterazioni = k
        convergente = residuo <= tol * scala
        if convergente:
            r = r_new
            break

        # Formula del PDF con il segno meno corretto.
        beta = -float(r_new @ Ap) / denominatore
        beta_std = float(r_new @ r_new) / float(r @ r)
        betas.append(beta)
        betas_standard.append(beta_std)
        p = r_new + beta * p
        r = r_new

    for nome, valori in storia.items():
        storia[nome] = np.asarray(valori)

    return {
        "x": x,
        "iterazioni": iterazioni,
        "convergente": convergente,
        "storia": storia,
        "alpha": np.asarray(alphas),
        "beta": np.asarray(betas),
        "beta_standard": np.asarray(betas_standard),
        "residual_vectors": residual_vectors,
        "direction_vectors": direction_vectors,
    }


def massima_ortogonalita(vettori, matvec=None, soglia_relativa=1e-10):
    """Massimo prodotto normalizzato fra coppie, escludendo vettori nulli.

    Se matvec e' presente, il prodotto e' p_i^T A p_j e le norme sono quelle
    indotte da A. Altrimenti si usa il comune prodotto scalare euclideo.
    """
    if len(vettori) < 2:
        return 0.0

    if matvec is None:
        immagini = vettori
        norme = np.asarray([np.linalg.norm(v) for v in vettori])
    else:
        immagini = [matvec(v) for v in vettori]
        norme = np.asarray([
            np.sqrt(max(0.0, float(v @ Av)))
            for v, Av in zip(vettori, immagini)
        ])

    soglia = soglia_relativa * max(1.0, float(np.max(norme)))
    massimo = 0.0
    for i in range(len(vettori)):
        for j in range(i + 1, len(vettori)):
            if min(norme[i], norme[j]) <= soglia:
                continue
            numeratore = abs(float(vettori[i] @ immagini[j]))
            denominatore = float(norme[i] * norme[j])
            if denominatore > 0.0:
                massimo = max(massimo, numeratore / denominatore)
    return massimo


# ---------------------------------------------------------------------------
# Banco di prova: diffusione 2D matrix-free con condizioni di Dirichlet.
# ---------------------------------------------------------------------------

def operatore_diffusione(N, D, Sigma_a):
    """Restituisce matvec(v) = A*v senza costruire A e il passo h."""
    h = 1.0 / (N + 1)
    c = D / h**2

    def matvec(v):
        u = np.asarray(v, dtype=float).reshape(N, N)
        U = np.pad(u, 1, mode="constant")
        Au = ((4.0 * c + Sigma_a) * u
              - c * (U[1:-1, :-2] + U[1:-1, 2:])
              - c * (U[:-2, 1:-1] + U[2:, 1:-1]))
        return Au.reshape(-1)

    return matvec, h


def matrice_densa(N, D, Sigma_a, h):
    """Matrice densa solo per soluzione di riferimento e controllo stencil."""
    c = D / h**2
    T = (np.diag(2.0 * c * np.ones(N))
         + np.diag(-c * np.ones(N - 1), 1)
         + np.diag(-c * np.ones(N - 1), -1))
    return (np.kron(np.eye(N), T) + np.kron(T, np.eye(N))
            + Sigma_a * np.eye(N * N))


def sorgente_generica(N, h):
    """Sorgente liscia che eccita molti autovettori, non un solo modo."""
    coordinata = np.arange(1, N + 1) * h
    X, Y = np.meshgrid(coordinata, coordinata)
    f = (1.0 + X * Y
         + np.exp(-((X - 0.3)**2 + (Y - 0.65)**2) / 0.02)
         + 0.1 * np.cos(5.0 * X - 3.0 * Y))
    return f.reshape(-1)


def condizionamento_analitico(N, D, Sigma_a, h):
    c = D / h**2
    theta = np.pi / (2.0 * (N + 1))
    lambda_min = 8.0 * c * np.sin(theta)**2 + Sigma_a
    lambda_max = 8.0 * c * np.cos(theta)**2 + Sigma_a
    return float(lambda_min), float(lambda_max), float(lambda_max / lambda_min)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=16)
    parser.add_argument("--D", type=float, default=1.0)
    parser.add_argument("--Sigma-a", type=float, default=0.5)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--max-iter", type=int, default=50000)
    args = parser.parse_args()

    if args.N < 1 or args.D <= 0.0 or args.Sigma_a < 0.0:
        raise ValueError("Servono N >= 1, D > 0 e Sigma_a >= 0.")

    N = args.N
    matvec, h = operatore_diffusione(N, args.D, args.Sigma_a)
    b = sorgente_generica(N, h)
    A = matrice_densa(N, args.D, args.Sigma_a, h)

    v_test = np.linspace(-1.0, 1.0, N * N)
    errore_stencil = float(np.max(np.abs(matvec(v_test) - A @ v_test)))
    if errore_stencil > 1e-10:
        raise RuntimeError("Lo stencil matrix-free non coincide con A.")

    riferimento = np.linalg.solve(A, b)
    lambda_min, lambda_max, kond = condizionamento_analitico(
        N, args.D, args.Sigma_a, h)

    risultato = conjugate_gradient(
        matvec, b, tol=args.tol, max_iter=args.max_iter,
        riferimento=riferimento)
    storia = risultato["storia"]

    ortho_residui = massima_ortogonalita(risultato["residual_vectors"])
    coniugazione = massima_ortogonalita(
        risultato["direction_vectors"], matvec=matvec)
    if risultato["beta"].size:
        differenza_beta = float(np.max(np.abs(
            risultato["beta"] - risultato["beta_standard"])))
    else:
        differenza_beta = 0.0

    print("CONJUGATE GRADIENT")
    print(f"Griglia: {N} x {N}; lambda min/max: {lambda_min:.6g}, "
          f"{lambda_max:.6g}; cond(A): {kond:.6f}")
    print(f"Controllo stencil: {errore_stencil:.3e}")
    print(f"Convergente: {risultato['convergente']}")
    print(f"Iterazioni: {risultato['iterazioni']}")
    print(f"Residuo vero finale: {storia['residuo_vero'][-1]:.3e}")
    print(f"Errore infinito finale: {storia['errore_inf'][-1]:.3e}")
    print(f"Errore in norma A finale: {storia['errore_A'][-1]:.3e}")
    print(f"Gap funzionale finale: {storia['gap_F'][-1]:.3e}")
    print(f"Max ortogonalita' dei residui: {ortho_residui:.3e}")
    print(f"Max A-coniugazione delle direzioni: {coniugazione:.3e}")
    print(f"Max |beta_PDF - beta_standard|: {differenza_beta:.3e}")

    fig, assi = plt.subplots(2, 2, figsize=(11, 8))
    k = np.arange(len(storia["residuo_vero"]))

    assi[0, 0].semilogy(k, storia["residuo_vero"], label="residuo vero")
    assi[0, 0].semilogy(k, storia["residuo_ricorsivo"], "--",
                        label="residuo ricorsivo")
    assi[0, 0].set_title("Residuo $\\|Ax-b\\|_2$")

    assi[0, 1].semilogy(k, storia["errore_A"], label="errore misurato")
    radice_k = np.sqrt(kond)
    fattore = (radice_k - 1.0) / (radice_k + 1.0)
    limite = 2.0 * storia["errore_A"][0] * fattore**k
    assi[0, 1].semilogy(k, limite, "k:", label="limite teorico")
    assi[0, 1].set_title("Errore in norma $A$")

    k_beta = np.arange(1, len(risultato["beta"]) + 1)
    assi[1, 0].plot(k_beta, risultato["beta"], label="formula del PDF")
    assi[1, 0].plot(k_beta, risultato["beta_standard"], "--",
                    label="forma standard")
    assi[1, 0].set_title("Coefficienti $\\beta$")

    mappa_errore = np.abs(risultato["x"] - riferimento).reshape(N, N)
    immagine = assi[1, 1].imshow(mappa_errore, origin="lower",
                                 extent=(0.0, 1.0, 0.0, 1.0))
    assi[1, 1].set_title("Errore finale sulla griglia")
    fig.colorbar(immagine, ax=assi[1, 1])

    for ax in (assi[0, 0], assi[0, 1], assi[1, 0]):
        ax.set_xlabel("iterazione k")
        ax.grid(True, which="both")
        ax.legend()
    assi[1, 1].set_xlabel("x")
    assi[1, 1].set_ylabel("y")
    fig.tight_layout()
    fig.savefig("conjugate_gradient_convergenza.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
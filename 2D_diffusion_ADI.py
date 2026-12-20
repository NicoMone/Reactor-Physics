"""
ADI per diffusione 2D stazionaria con assorbimento:

    -D (phi_xx + phi_yy) + Sigma_a phi = f  in (0,1)^2,
    phi = 0 sul bordo.

La discretizzazione e' quella a 5 punti del PDF (p. 100), mentre i due
semi-passi ADI sono quelli delle pp. 111-114:

    (H + Sigma/2 + omega I) phi_half =
        (omega I - V - Sigma/2) phi_old + s
    (V + Sigma/2 + omega I) phi_new =
        (omega I - H - Sigma/2) phi_half + s.

Convenzione degli indici: nel vettore phi[i,j], i e' l'indice x e j e' l'indice
y, come nel PDF. Negli array NumPy usiamo pero' u[j,i], con j riga e i colonna;
l'indice x varia quindi piu' rapidamente. Di conseguenza H (parte x) e' una
matrice a blocchi tridiagonali e V (parte y) e' una matrice a banda. Il primo
semi-passo risolve le righe con Thomas; il secondo risolve le colonne, che e'
il riordino/permutazione indicato a p. 113.

Vengono distinti:
  - errore iterativo: phi_ADI - phi_discreto, con phi_discreto da solve diretta;
  - errore di discretizzazione: phi_discreto - phi_esatto_continuo.

La soluzione manifatturiera contiene piu' modi di Fourier e permette uno studio
dell'ordine di convergenza spaziale. Thomas e' implementato qui esplicitamente;
np.linalg.solve e' usato solo per controlli di riferimento sulla griglia media.
"""

import numpy as np
import matplotlib.pyplot as plt


# (p, q, coefficiente) per sin(p pi x) sin(q pi y).
MODI = ((1, 1, 1.0), (2, 1, 0.35), (1, 3, 0.20))


def thomas(a, b, c, d):
    """Risolve un sistema tridiagonale senza pivoting.

    a: diagonale inferiore, lunghezza n-1
    b: diagonale principale, lunghezza n
    c: diagonale superiore, lunghezza n-1
    d: termine noto, lunghezza n
    """
    a = np.asarray(a, dtype=float)
    b = np.array(b, dtype=float, copy=True)
    c = np.asarray(c, dtype=float)
    d = np.array(d, dtype=float, copy=True)
    n = b.size

    if d.size != n or a.size != max(0, n - 1) or c.size != max(0, n - 1):
        raise ValueError("Dimensioni incompatibili nel sistema tridiagonale.")

    # Eliminazione in avanti.
    for i in range(1, n):
        if b[i - 1] == 0.0:
            raise np.linalg.LinAlgError("Pivot nullo in Thomas.")
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    # Sostituzione all'indietro.
    x = np.zeros(n)
    if b[-1] == 0.0:
        raise np.linalg.LinAlgError("Pivot nullo in Thomas.")
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def applica_H(u, D, hx):
    """Applica la parte x: accoppiamento fra colonne della stessa riga."""
    cx = D / hx**2
    U = np.pad(u, 1, mode="constant")  # bordo di Dirichlet omogeneo
    return cx * (2.0 * u - U[1:-1, :-2] - U[1:-1, 2:])


def applica_V(u, D, hy):
    """Applica la parte y: accoppiamento fra righe della stessa colonna."""
    cy = D / hy**2
    U = np.pad(u, 1, mode="constant")
    return cy * (2.0 * u - U[:-2, 1:-1] - U[2:, 1:-1])


def applica_A(u, D, Sigma_a, hx, hy):
    """Applica A = H + V + Sigma senza costruire la matrice densa."""
    return (applica_H(u, D, hx) + applica_V(u, D, hy)
            + Sigma_a * u)


def soluzione_manifatturiera(nx, ny, D, Sigma_a):
    """Restituisce soluzione esatta e sorgente analitica sui nodi interni."""
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    x = np.arange(1, nx + 1) * hx
    y = np.arange(1, ny + 1) * hy
    X, Y = np.meshgrid(x, y)  # shape (ny, nx): u[j,i]

    esatta = np.zeros((ny, nx))
    sorgente = np.zeros((ny, nx))
    for p, q, coeff in MODI:
        modo = np.sin(p * np.pi * X) * np.sin(q * np.pi * Y)
        esatta += coeff * modo
        sorgente += coeff * (D * (p**2 + q**2) * np.pi**2 + Sigma_a) * modo

    return x, y, esatta, sorgente, hx, hy


def operatori_densi(nx, ny, D, Sigma_a, hx, hy):
    """Costruisce H, V, Sigma e A solo per i controlli di riferimento."""
    Tx = (np.diag(2.0 * D / hx**2 * np.ones(nx))
          + np.diag(-D / hx**2 * np.ones(nx - 1), 1)
          + np.diag(-D / hx**2 * np.ones(nx - 1), -1))
    Ty = (np.diag(2.0 * D / hy**2 * np.ones(ny))
          + np.diag(-D / hy**2 * np.ones(ny - 1), 1)
          + np.diag(-D / hy**2 * np.ones(ny - 1), -1))

    H = np.kron(np.eye(ny), Tx)
    V = np.kron(Ty, np.eye(nx))
    Sigma = Sigma_a * np.eye(nx * ny)
    return H, V, Sigma, H + V + Sigma


def omega_separabile(nx, ny, D, Sigma_a, hx, hy):
    """Scelta costante omega = sqrt(alpha beta), pp. 115-117.

    Per coefficienti costanti gli autovalori di H + Sigma/2 e V + Sigma/2
    sono noti analiticamente. alpha e beta delimitano il loro insieme unito.
    """
    kx = np.arange(1, nx + 1)
    ky = np.arange(1, ny + 1)
    lambda_x = (4.0 * D / hx**2
                * np.sin(kx * np.pi / (2.0 * (nx + 1)))**2
                + 0.5 * Sigma_a)
    lambda_y = (4.0 * D / hy**2
                * np.sin(ky * np.pi / (2.0 * (ny + 1)))**2
                + 0.5 * Sigma_a)

    alpha = min(lambda_x[0], lambda_y[0])
    beta = max(lambda_x[-1], lambda_y[-1])
    return float(np.sqrt(alpha * beta)), float(alpha), float(beta)


def J_e_Q_densi(H, V, Sigma, s, omega):
    """J e Q per verifica; non usati per avanzare la soluzione 2D."""
    n = s.size
    I = np.eye(n)
    M_H = H + 0.5 * Sigma + omega * I
    M_V = V + 0.5 * Sigma + omega * I
    N_H = omega * I - V - 0.5 * Sigma
    N_V = omega * I - H - 0.5 * Sigma

    X_H = np.linalg.solve(M_H, N_H)
    shat_H = np.linalg.solve(M_H, s)
    J = np.linalg.solve(M_V, N_V @ X_H)
    Q = np.linalg.solve(M_V, N_V @ shat_H + s)
    return J, Q


def adi_diffusione(D, Sigma_a, sorgente, hx, hy, omega,
                   tol=1e-11, max_iter=5000, riferimento=None):
    """ADI matrix-free con Thomas sulle righe e poi sulle colonne.

    omega puo' essere uno scalare oppure una sequenza: in tal caso i valori
    sono usati ciclicamente, omega_m = omega[(m-1) % len(omega)].
    """
    sorgente = np.asarray(sorgente, dtype=float)
    ny, nx = sorgente.shape
    omegas = np.atleast_1d(np.asarray(omega, dtype=float))
    if np.any(omegas <= 0.0):
        raise ValueError("Tutti i parametri omega devono essere positivi.")

    cx = D / hx**2
    cy = D / hy**2
    a_x = -cx * np.ones(max(0, nx - 1))
    c_x = -cx * np.ones(max(0, nx - 1))
    a_y = -cy * np.ones(max(0, ny - 1))
    c_y = -cy * np.ones(max(0, ny - 1))

    phi = np.zeros((ny, nx))
    residui = []
    errori_iterativi = []
    scala = max(1.0, float(np.max(np.abs(sorgente))))

    for m in range(1, max_iter + 1):
        w = float(omegas[(m - 1) % omegas.size])

        # Primo semi-passo: H + Sigma/2 + w I implicito lungo x.
        # Per ogni riga j si risolve un sistema tridiagonale di dimensione nx.
        rhs = (w * phi - applica_V(phi, D, hy)
               - 0.5 * Sigma_a * phi + sorgente)
        phi_half = np.zeros_like(phi)
        for j in range(ny):
            b = np.full(nx, 2.0 * cx + 0.5 * Sigma_a + w)
            phi_half[j, :] = thomas(a_x, b, c_x, rhs[j, :])

        # Secondo semi-passo: V + Sigma/2 + w I implicito lungo y.
        # Risolvere le colonne equivale al riordino con permutazione P.
        rhs = (w * phi_half - applica_H(phi_half, D, hx)
               - 0.5 * Sigma_a * phi_half + sorgente)
        phi_new = np.zeros_like(phi)
        for i in range(nx):
            b = np.full(ny, 2.0 * cy + 0.5 * Sigma_a + w)
            phi_new[:, i] = thomas(a_y, b, c_y, rhs[:, i])

        # Residuo del sistema fisico A phi = s.
        res = float(np.max(np.abs(
            applica_A(phi_new, D, Sigma_a, hx, hy) - sorgente)))
        residui.append(res)

        if riferimento is not None:
            errori_iterativi.append(float(np.max(np.abs(phi_new - riferimento))))

        phi = phi_new
        if res <= tol * scala:
            break
    else:
        print(f"Attenzione: max_iter raggiunto, residuo = {residui[-1]:.3e}")

    return (phi, m, np.asarray(residui), np.asarray(errori_iterativi))


def main():
    D = 1.0
    Sigma_a = 0.5
    N = 15
    tol = 1e-12
    max_iter = 5000

    # ----- Controllo su una griglia con soluzione diretta di riferimento -----
    x, y, esatta, sorgente, hx, hy = soluzione_manifatturiera(N, N, D, Sigma_a)
    H, V, Sigma, A = operatori_densi(N, N, D, Sigma_a, hx, hy)
    phi_discreto = np.linalg.solve(A, sorgente.reshape(-1)).reshape(N, N)
    omega, alpha, beta = omega_separabile(N, N, D, Sigma_a, hx, hy)

    J, Q = J_e_Q_densi(H, V, Sigma, sorgente.reshape(-1), omega)
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    punto_fisso = float(np.max(np.abs(
        J @ phi_discreto.reshape(-1) + Q - phi_discreto.reshape(-1))))

    phi, iterazioni, residui, errori = adi_diffusione(
        D, Sigma_a, sorgente, hx, hy, omega,
        tol=tol, max_iter=max_iter, riferimento=phi_discreto)

    errore_discretizzazione = float(np.max(np.abs(phi - esatta)))
    print("=== Diffusione 2D: griglia di controllo ===")
    print(f"Griglia interna: {N} x {N}; hx = {hx:.6f}, hy = {hy:.6f}")
    print(f"alpha = {alpha:.6f}, beta = {beta:.6f}, omega = {omega:.6f}")
    print(f"rho(J_omega) = {rho:.6f}")
    print(f"Coerenza del punto fisso = {punto_fisso:.3e}")
    print(f"Iterazioni ADI = {iterazioni}")
    print(f"Residuo finale ||A phi - s||_inf = {residui[-1]:.3e}")
    print(f"Errore iterativo finale = {errori[-1]:.3e}")
    print(f"Errore contro la soluzione continua = {errore_discretizzazione:.3e}")

    # ----- Convergenza iterativa -----
    k = np.arange(1, len(residui) + 1)
    plt.figure(figsize=(8, 5))
    plt.semilogy(k, residui, "o-", label="residuo ||A phi - s||_inf")
    plt.semilogy(k, errori, "s-", label="errore iterativo contro solve diretta")
    plt.xlabel("iterazione m")
    plt.ylabel("norma infinito")
    plt.title("ADI per diffusione 2D: convergenza iterativa")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("adi_diffusione_convergenza.png", dpi=150)
    plt.show()

    # ----- Convergenza spaziale: N+1 raddoppia, quindi h si dimezza -----
    print("\n=== Studio di convergenza spaziale ===")
    print("N     h          iterazioni   errore_vs_esatto   ordine")
    Ns = (3, 7, 15, 31)
    h_valori = []
    errori_spaziali = []

    for n in Ns:
        _, _, esatta_n, sorgente_n, hx_n, hy_n = soluzione_manifatturiera(
            n, n, D, Sigma_a)
        omega_n, _, _ = omega_separabile(n, n, D, Sigma_a, hx_n, hy_n)
        phi_n, iter_n, res_n, _ = adi_diffusione(
            D, Sigma_a, sorgente_n, hx_n, hy_n, omega_n,
            tol=tol, max_iter=max_iter)

        errore_n = float(np.max(np.abs(phi_n - esatta_n)))
        h_valori.append(hx_n)
        errori_spaziali.append(errore_n)
        print(f"{n:2d}    {hx_n:.6f}   {iter_n:8d}      {errore_n:.6e}")

    h_valori = np.asarray(h_valori)
    errori_spaziali = np.asarray(errori_spaziali)
    ordini = np.log2(errori_spaziali[:-1] / errori_spaziali[1:])
    for i, ordine in enumerate(ordini):
        print(f"Ordine stimato {Ns[i]} -> {Ns[i + 1]}: {ordine:.3f}")

    riferimento_h2 = errori_spaziali[0] * (h_valori / h_valori[0])**2
    plt.figure(figsize=(8, 5))
    plt.loglog(h_valori, errori_spaziali, "o-", label="errore ADI vs soluzione esatta")
    plt.loglog(h_valori, riferimento_h2, "--", label="riferimento O(h^2)")
    plt.xlabel("h")
    plt.ylabel("errore massimo sui nodi interni")
    plt.title("Convergenza spaziale della discretizzazione a 5 punti")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("adi_diffusione_ordine_spaziale.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
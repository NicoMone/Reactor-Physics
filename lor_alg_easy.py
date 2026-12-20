import numpy as np
import matplotlib.pyplot as plt


def thomas_line(T, rhs):
    """Risolve T x = rhs con Thomas; T deve essere tridiagonale."""
    m = T.shape[0]

    if m == 1:
        return np.array([rhs[0] / T[0, 0]], dtype=float)

    a = np.diag(T, -1).astype(float).copy()  # diagonale inferiore
    b = np.diag(T).astype(float).copy()      # diagonale principale
    c = np.diag(T, 1).astype(float).copy()   # diagonale superiore
    d = np.array(rhs, dtype=float, copy=True)

    # Controllo che il blocco sia effettivamente tridiagonale
    T_tri = np.diag(b) + np.diag(a, -1) + np.diag(c, 1)
    if not np.allclose(T, T_tri):
        raise ValueError("Il blocco della linea non e' tridiagonale.")

    # Eliminazione in avanti
    for i in range(1, m):
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    # Sostituzione all'indietro
    x = np.zeros(m)
    x[-1] = d[-1] / b[-1]

    for i in range(m - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return x


def split_lines(B, line_size):
    """Divide B = D + L + U in blocchi di dimensione line_size."""
    n = B.shape[0]

    if line_size < 1 or n % line_size != 0:
        raise ValueError("line_size deve dividere il numero di incognite.")

    D = np.zeros_like(B, dtype=float)  # blocchi dentro le linee
    L = np.zeros_like(B, dtype=float)  # linee precedenti
    U = np.zeros_like(B, dtype=float)  # linee successive

    for i in range(0, n, line_size):
        si = slice(i, i + line_size)

        for j in range(0, n, line_size):
            sj = slice(j, j + line_size)

            if i == j:
                D[si, sj] = B[si, sj]
            elif i > j:
                L[si, sj] = B[si, sj]
            else:
                U[si, sj] = B[si, sj]

    return D, L, U


def solve_lower_lines(D, L, rhs, omega, line_size):
    """Risolve (D + omega*L) x = rhs procedendo linea per linea."""
    n = D.shape[0]
    x = np.zeros(n)

    for i in range(0, n, line_size):
        si = slice(i, i + line_size)
        r = rhs[si].copy()

        # Contributo delle linee precedenti, gia' aggiornate
        if i > 0:
            r -= omega * (L[si, :i] @ x[:i])

        # Blocco diagonale della linea corrente
        T = D[si, si]
        x[si] = thomas_line(T, r)

    return x


def lor_matrices(B, S, line_size, omega):
    """Costruisce H_lor e q_lor senza inverse esplicite."""
    if omega == 0:
        raise ValueError("omega deve essere diverso da zero.")

    n = B.shape[0]
    D, L, U = split_lines(B, line_size)

    # (D + omega*L) phi_new = R phi_old + omega*S
    R = (1.0 - omega) * D - omega * U

    # Colonne di H_lor = (D + omega*L)^(-1) R
    H_lor = np.zeros((n, n))

    for j in range(n):
        H_lor[:, j] = solve_lower_lines(
            D, L, R[:, j], omega, line_size
        )

    q_lor = solve_lower_lines(
        D, L, omega * S, omega, line_size
    )

    return H_lor, q_lor


def lor(B, S, line_size, omega, tol=1e-10, max_iter=1000):
    """Line over-relaxation per il sistema B @ phi = S."""
    H_lor, q_lor = lor_matrices(B, S, line_size, omega)
    rho = np.max(np.abs(np.linalg.eigvals(H_lor)))

    phi = np.zeros(B.shape[0])
    residui = []
    scala = max(1.0, float(np.max(np.abs(S))))

    for k in range(1, max_iter + 1):
        phi_new = H_lor @ phi + q_lor

        # Stesso residuo del sistema usato per Jacobi, GS e SOR
        res = np.max(np.abs(B @ phi_new - S))
        residui.append(res)
        phi = phi_new

        if res <= tol * scala:
            break
    else:
        print(f"max_iter raggiunto: residuo = {res:.3e}")

    return phi, k, rho, residui


def poisson_2d(nx, ny):
    """
    Laplaciano 2D a 5 punti.
    Le incognite sono ordinate linea per linea:
    ogni linea contiene ny incognite consecutive.
    """
    Tx = (np.diag(2.0 * np.ones(nx))
          + np.diag(-np.ones(nx - 1), 1)
          + np.diag(-np.ones(nx - 1), -1))

    Ty = (np.diag(2.0 * np.ones(ny))
          + np.diag(-np.ones(ny - 1), 1)
          + np.diag(-np.ones(ny - 1), -1))

    return (np.kron(Tx, np.eye(ny))
            + np.kron(np.eye(nx), Ty))


if __name__ == "__main__":
    # Esempio 2D completamente eseguito
    nx, ny = 6, 6
    B = poisson_2d(nx, ny)
    S = np.ones(nx * ny)

    phi_esatta = np.linalg.solve(B, S)

    omega = 1.3
    tol = 1e-10

    casi = [
        ("SOR a punti", 1, omega),
        ("Gauss-Seidel per linee", ny, 1.0),
        ("LOR", ny, omega),
    ]

    plt.figure(figsize=(8, 5))

    for nome, line_size, w in casi:
        phi, k, rho, residui = lor(
            B, S, line_size, w, tol=tol
        )

        errore = np.max(np.abs(phi - phi_esatta))

        print(
            f"{nome:26s} iter={k:4d}  rho={rho:.4f}  "
            f"errore={errore:.3e}  "
            f"residuo={residui[-1]:.3e}"
        )

        plt.semilogy(
            range(1, len(residui) + 1),
            residui,
            label=f"{nome} (rho={rho:.3f})"
        )

    scala = max(1.0, float(np.max(np.abs(S))))
    plt.axhline(
        tol * scala,
        color="gray",
        linestyle="--",
        label="tolleranza"
    )

    plt.xlabel("iterazione k")
    plt.ylabel(r"residuo $||B\phi_k-S||_\infty$")
    plt.title("SOR a punti, Gauss-Seidel per linee e LOR")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("lor_convergenza.png", dpi=150)
    plt.show()
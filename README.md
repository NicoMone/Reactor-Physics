# Reactor-Physics

In this folder many python scripts can be found, they were all written while preparing the exam for the course of "Physics and numerical models for nuclear reactors", attended in the year 2025-2026 and held by professor Valerio Giusti for the master's degree in nuclear engineering at the University of Pisa.

## Numerical methods to solve systems:
- _thomas_alg_easy.py_ : implements Thomas alghoritms to an already tri-diagonal matrix of size NxN in input, the input is the file thomas_sistema.txt and is a Nx(N+1) matrix with the last column representing the vector of known values and the rest of entries are coefficients to the system;
- _jacobi_alg_easy.py_ : implements Jacobi's method to a generic NxN matrix, the input is the file jacobi_sistema.txt and is formatted just as in Thomas algorithm (but the matrix doesn't have to be tri-diagonal);
- _jacobi_alg_errore.py_: same as above, moreover, it computes the error during iterations so that it can plot it at the end and verify the trend studied;

## Numerical methods applied to reactor physics:
- jacobi_alg_diffusion.py

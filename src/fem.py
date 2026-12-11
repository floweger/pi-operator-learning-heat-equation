import time
import numpy as np
from skfem import (MeshQuad, Basis, ElementQuad1, LinearForm, BilinearForm, condense, solve)
from skfem.helpers import grad, dot

def make_basis(n: int) -> Basis:
    x = np.linspace(0.0, 1.0, n)
    return Basis(MeshQuad.init_tensor(x, x), ElementQuad1())

@BilinearForm
def diffusion(u, v, w):
    return w["kappa"] * dot(grad(u), grad(v))

@LinearForm
def unit_source(v, w):
    return 1.0 * v

def solve_sample(basis: Basis, kappa_nodal: np.ndarray):
    t0 = time.perf_counter()
    A = diffusion.assemble(basis, kappa=basis.interpolate(kappa_nodal))
    b = unit_source.assemble(basis)
    t_assemble = time.perf_counter() - t0

    t0 = time.perf_counter()
    u = solve(*condense(A, b, D=basis.get_dofs()))
    t_solve = time.perf_counter() - t0

    return u, {"t_assemble": t_assemble,
               "t_solve": t_solve,
               "n_dofs": basis.N}

def grid_permutation(basis, n: int) -> np.ndarray:
    coords = basis.doflocs
    if coords.shape[1] != n * n:
        raise ValueError(
            f"expected {n * n} DOFs on an {n}x{n} gird, got {coords.shape[1]}"
        )

    x = np.round(coords[0], 12)
    y = np.round(coords[1], 12)

    return np.lexsort((y, x))

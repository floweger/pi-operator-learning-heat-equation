import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fem import make_basis, grid_permutation, solve_sample

KAPPA = 5.0
RESOLUTIONS = [8, 16, 32, 64, 128]
OUT_DIR = Path("results/verification")

def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"

def write_results(rows, kappa):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "kappa": kappa,
        "element": "ElementQuad1",
        "expected_order": 2,
        "git_hash": git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "rows": rows,
    }
    (OUT_DIR / "convergence.json").write_text(json.dumps(payload, indent=2))

    lines = [
        f"# Solver verification (constant kappa = {kappa})",
        "",
        f"Element: bilinear (ElementQuad1), expected L2 order: 2.",
        f"Commit '{payload['git_hash'][:8]}', {payload['timestamp_utc']}.",
        "",
        "| n | h | DOFs | rel. L2 error | observed order |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        order = "-" if r["order"] is None else f"{r['order']:.2f}"
        lines.append(
            f"| {r['n']} | {r['h']:.4f} | {r['n_dofs']} "
            f"| {r['rel_l2']:.3e} | {order} |"
        )
        lines.append("")
        (OUT_DIR / "convergence.md").write_text("\n".join(lines))

def analytical(x, y, kappa, n_terms=100):
    modes = np.arange(1, n_terms + 1, 2) # odd modes only
    m, n = np.meshgrid(modes, modes, indexing="ij")

    coeff = 16.0 / (np.pi**4 * kappa * m * n * (m**2 + n**2))

    sx = np.sin(np.pi * m[..., None] * x)
    sy = np.sin(np.pi * n[..., None] * y)
    return np.einsum("mn, mnk, mnk->k", coeff, sx, sy)

def l2_error(basis, u_fem, kappa):
    u_exact = analytical(basis.doflocs[0], basis.doflocs[1], kappa)
    diff = basis.interpolate(u_fem - u_exact)
    ref = basis.interpolate(u_exact)

    from skfem import Functional

    @Functional
    def squared(w):
        return w["f"] ** 2

    num = squared.assemble(basis, f=diff)
    den = squared.assemble(basis, f=ref)
    return np.sqrt(num / den)

def main():
    rows = []
    prev_err = None

    print(f"{'n':>6} {'h':>10} {'rel. L2':>12} {'order':>8}")
    for n in RESOLUTIONS:
        basis = make_basis(n)

        kappa_dofs = np.full(basis.N, KAPPA)
        u, _ = solve_sample(basis, kappa_dofs)

        err = float(l2_error(basis, u, KAPPA))
        h = 1.0 / (n - 1)

        order = None if prev_err is None else float(np.log2(prev_err / err))

        rows.append({
            "n": n, "h": h, "n_dofs": int(basis.N),
            "rel_l2": err, "order": order
        })

        shown = "" if order is None else f"{order:8.2f}"
        print(f"{n:6d} {h:10.4f} {err:12.3e} {shown:>8}")
        prev_err = err

    write_results(rows, KAPPA)

    final_order = rows[-1]["order"]
    if abs(final_order - 2.0) > 0.15:
        raise SystemExit(
            f"Observed order {final_order:.2f} deviates from the expected 2; "
            "check boundary conditions, source term and quadrature."
        )
    print(f"\nOK — final observed order {final_order:.2f}")
    print(f"Wrote {OUT_DIR / 'convergence.json'} and convergence.md")

if __name__ == "__main__":
    main()
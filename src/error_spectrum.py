"""How large and how fine-grained are the prediction errors of each model?

For every run and every test field, the error e = prediction - FEM (physical
units) is split into sine modes sin(k pi x) sin(l pi y) on the interior nodes
(type-I discrete sine transform; these are the natural modes for u = 0 on the
boundary). The energy of mode (k, l) is its squared coefficient. Reported per
run, as mean and quartiles over the 256 test fields:

  rel_l2       relative L2 error of the field
  k_mean       energy-weighted mean wavenumber sqrt(k^2 + l^2) of the error:
               small = smooth, large-scale error; large = patchy, small-scale
  wavelength   2 / k_mean, a typical length of the error pattern in domain
               units (the domain has length 1, the kappa filter length is 0.1)
  high_share   share of the error energy in modes with sqrt(k^2 + l^2) > 10,
               i.e. wavelengths below 0.2

It also picks a representative test field for plot_prediction.py: the one
whose error is closest to the median of every run at the same time
(smallest largest |log(error / median error)| over the runs).

Usage:
    python src/error_spectrum.py --run RUN [RUN ...] [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dstn

from plot_prediction import load_run
from verify import git_hash

K_HIGH = 10


@torch.no_grad()
def all_errors(model, test, architecture, chunk=32):
    """Prediction minus FEM for every test field, (n, res, res), physical units."""
    out = []
    for start in range(0, test.n_samples, chunk):
        idx = torch.arange(start, min(start + chunk, test.n_samples), device=test.coords.device)
        if architecture == "fno":
            kappa_n, coords, _, _ = test.grid_batch(idx)
            u_n = model(kappa_n, coords).reshape(len(idx), -1)
        else:
            u_n = model(test.branch[idx], test.coords)
        out.append((test.denormalize(u_n) - test.u_raw[idx]).cpu().numpy())
    return np.concatenate(out).reshape(-1, test.res, test.res)


def spectrum_stats(errors, u_fem):
    """Per-field relative error, mean wavenumber and high-wavenumber share."""
    inner = errors[:, 1:-1, 1:-1]
    coeff = dstn(inner, type=1, axes=(1, 2), norm="ortho")
    energy = coeff ** 2
    n = inner.shape[1]
    k = np.arange(1, n + 1)
    k_abs = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    total = energy.sum(axis=(1, 2))
    k_mean = (energy * k_abs).sum(axis=(1, 2)) / total
    high = (energy * (k_abs > K_HIGH)).sum(axis=(1, 2)) / total
    rel = (np.linalg.norm(errors.reshape(len(errors), -1), axis=1)
           / np.linalg.norm(u_fem.reshape(len(u_fem), -1), axis=1))
    return rel, k_mean, high


def summary(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return {"mean": float(np.mean(values)), "median": float(med),
            "q1": float(q1), "q3": float(q3)}


def main(run_names, out_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results, rel_all = [], []
    for name in run_names:
        model, test, architecture, arch, regime = load_run(name, device)
        errors = all_errors(model, test, architecture)
        u_fem = test.u_raw.cpu().numpy().reshape(-1, test.res, test.res)
        rel, k_mean, high = spectrum_stats(errors, u_fem)
        rel_all.append(rel)
        results.append({"run": name, "model": arch, "regime": regime,
                        "rel_l2": summary(rel), "k_mean": summary(k_mean),
                        "wavelength_median": float(2.0 / np.median(k_mean)),
                        "high_share": summary(high)})

    # Representative field: closest to the median error of every run at once.
    rel_all = np.array(rel_all)
    spread = np.abs(np.log(rel_all / np.median(rel_all, axis=1, keepdims=True))).max(axis=0)
    sample = int(np.argmin(spread))

    print(f"{'run':<30} {'model, regime':<22} {'rel. L2 (median)':>16} "
          f"{'k_mean (median, IQR)':>22} {'wavelength':>10} {'share k>' + str(K_HIGH):>11}")
    for r in results:
        k = r["k_mean"]
        print(f"{r['run']:<30} {r['model'] + ', ' + r['regime']:<22} "
              f"{r['rel_l2']['median']:>16.4f} "
              f"{k['median']:>8.1f} ({k['q1']:.1f}-{k['q3']:.1f})    "
              f"{r['wavelength_median']:>10.3f} {r['high_share']['median']:>11.2f}")
    print(f"\nRepresentative test field: {sample} "
          f"(every run within a factor {np.exp(spread[sample]):.2f} of its median error)")
    for r, rel in zip(results, rel_all):
        print(f"  {r['run']:<30} field {sample}: {rel[sample]:.4f}  "
              f"(median {r['rel_l2']['median']:.4f})")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_spectrum.json").write_text(json.dumps({
        "k_high": K_HIGH,
        "representative_sample": sample,
        "representative_spread_factor": float(np.exp(spread[sample])),
        "plotting_commit": git_hash(),
        "runs": results,
    }, indent=2))
    print(f"\nWrote {out_dir / 'error_spectrum.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results") / "figures")
    args = parser.parse_args()
    main(args.run, args.out)

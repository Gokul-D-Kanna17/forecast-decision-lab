# Reproduce an experiment

## Portable quickstart

Use a fresh Python 3.10+ environment, unpack the source, cd into it and run
`python -m pip install .`. For the optional model, install `.[ml]`; Python
3.12 is the verified optional-model environment. Then follow the README
examples. Choose new output paths for repeat runs. Inspect manifest.json
for interpreter and library versions, configuration and artifact hashes.
Floating-point output from the optional adapter is not promised to be
byte-identical across machines, library versions, threads or BLAS builds.

## Hash-locked test environment

These locks target CPython 3.12, Linux x86_64 with a compatible manylinux
runtime. Other platforms should use the portable install and record their
resolved package versions. Do not mix environments with the reference hashes.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes \
  -r locks/build-linux-x86_64-py312.txt -r locks/ml-linux-x86_64-py312.txt
python -m pip install --no-deps --no-build-isolation .
python -m pip check
python -m unittest discover -s tests -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  forecast-decision-lab run examples/replicated_ml.json --out ridge-output
```

Omit the ML lock for the core-only environment. For offline installation,
prefetch the exact wheels with pip download and repeat the lock install with
`--no-index --find-links <wheelhouse>`. Third-party wheels are not included
in the source archive.

## What the intervals mean

In schema v2, output first separates scenarios; each model result includes
metric means and its paired contrast to the specified reference. The raw
trace outcomes and identifiers let you recompute those contrasts. A bootstrap
draw resamples *whole seed-level paired differences*, not days. There are
2,000 deterministic draws, with linear percentile endpoints (2.5% and
97.5%). With fewer than two eligible pairs, dispersion and intervals are
null. All-identical differences give a collapsed interval. For fill rate,
only seeds where both forecasts have defined outcomes enter the contrast.
A rate difference of 0.02 means 2 percentage points.

Intervals quantify Monte Carlo variation under this demand generator,
holding the fixed scenarios, parameter values and policy constant. They do
not describe real-world uncertainty or adjust for multiple comparisons;
small cohorts can produce unstable intervals. Do not pool scenarios as
independent draws, interpret intervals as product evidence, or choose the
reference after seeing the results.

# Contributing

Submit a minimal synthetic example with the Python version, toolkit version,
configuration, and expected versus observed result. Don't attach business
records, private thesis files, credentials or unauthorised datasets.

Run:
```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m pip check
```

For the optional ML adapter, install `.[ml]` and run the same suite. Document
any model fallback or output-affecting dependency change. For event timing,
forecast visibility, metrics or uncertainty changes, include a hand-checked
fixture and explain how comparability across models is preserved.

Keep examples deterministic. Do not copy external code or data unless
compatible licensing, provenance and notices have been reviewed. During
private review, send changes to the maintainer rather than publishing a fork.

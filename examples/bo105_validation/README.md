# BO-105 evidence bundle · Olegequ

Read [the validation page](../../docs/bo105_validation.md) before interpreting
the numbers. The role of every NASA point is explicit in `reference_points.json`.
`published/performance_comparison.csv` was recomputed with the current kernel;
the fitted parameters are frozen, and matched-thrust CT is imposed.

`published/deck_response.csv` contains only selected derived channels from
existing CFD-driven trajectories. It is an archival model/step-size comparison,
not an experimental aircraft-response measurement. Its source hashes and
checks are in `published/deck_provenance.json`.

Run `reproduce_performance.py --help` for a fresh wind-tunnel point computation.
Run `make_figures.py` to regenerate the README figures from committed evidence.
No raw CFD, report PDF or manuscript is needed for these two commands.

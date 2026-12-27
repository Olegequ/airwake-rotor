# BO-105 validation and numerical verification · Olegequ

This page separates **a low-speed wind-tunnel rotor-performance comparison**
from **archived deck-response model and step-size comparisons**. Neither is
a validation of the complete BO-105 flight dynamics or flight-safety envelope.
The raw CFD volume, manuscript and original report PDF are not distributed.

## NASA rotor-performance comparison: recomputed with this update

Reference: Peterson, *Full-scale hingeless rotor performance and loads*,
[NASA TM-110356 (1995), Appendix C](https://ntrs.nasa.gov/citations/19950026278).
The selected numeric entries and printed-page anchors are supplied in
[reference_points.json](../examples/bo105_validation/reference_points.json).
The official NASA record identifies the report as public-use-permitted.

The existing low-speed configuration fixes the collective datum at 0.7R,
precone at 2.5 degrees, and uses a 24-element aerodynamic span. Its effective
lift slope (4.885272309 /rad) and profile drag coefficient (0.007810458)
were previously fitted to **four calibration points**: 18/10, 18/12, 41/32,
41/34. The fitting objective used thrust at tabulated controls and shaft power
at matched thrust. These values were frozen for this update: **no refitting**.
The other three points, 18/11, 41/33 and 21/8, were withheld from that fit.
See [calibration provenance](../examples/bo105_validation/calibration_provenance.json).

All seven points and both control treatments were recomputed using the current
`DeckRelativeRotor` implementation, the oblique-flap variant, a uniform tunnel
velocity and 72 azimuth steps/revolution (5 degrees), with RK4 and periodic
shooting. The largest periodic closure residual was 7.79e-13. The saved phase
audits reported zero lift-saturation, reverse-flow, angle-of-attack, Mach and
Reynolds domain flags. These are numerical checks, not measurement uncertainty.

![BO-105 measured versus predicted rotor coefficients, including hub-moment discrepancies](assets/bo105_performance.png)

| Withheld point | Thrust at tabulated controls: relative error | Shaft power at matched thrust: relative error |
| --- | ---: | ---: |
| 18/11 | -1.1487% | +0.9037% |
| 41/33 | +2.6609% | -1.5238% |
| 21/8 | +1.4939% | -0.5344% |

Errors are `(predicted - measured) / measured × 100`. All coefficients are
dimensionless. In the matched-thrust treatment **thrust is imposed**, so its
agreement must not be counted as an independent prediction. The power result
is shaft power, not engine power. Wind/shaft force and moment sign conventions
are explicit in the reproduction script.

The lower panels deliberately show substantial hub roll/pitch moment errors,
including sign disagreement. The simple polar and uniform-inflow model are
insufficient evidence of accurate hub loads or full aircraft response. The
historical additional tunnel-gradient fit is excluded from these new results.
Small near-zero measured moments also make percentage errors misleading;
inspect the dimensionless moment coefficients directly.

Source: [all predictions and measurements](../examples/bo105_validation/published/performance_comparison.csv),
[solver and kernel audit](../examples/bo105_validation/published/performance_audit.json).

## Deck response: archived model comparison and convergence recheck

These are existing research time histories, re-exported and numerically
rechecked for this update. **The underlying CFD-driven trajectories were not
rerun.** Only five derived response channels over 1–11 s are distributed,
with 801 synchronized samples at 0.0125 s intervals. The original inferred
hub position remains provisional; original time-axis provenance still needs
confirmation before quantitative aircraft interpretation.

The flap-only and flap-plus-lag models each use their own periodic trim,
and share the imposed CFD input and ideal station-keeping assumptions.
The lag frequency 0.74/rev and structural damping ratio 0.03 are reference-model
choices from [Johnson, NASA TM-73262, printed p. 2](https://ntrs.nasa.gov/citations/19770020161),
not identified BO-105 damper measurements.

![Archived BO-105 roll, pitch and heave histories for flap-only and coupled flap-lag models](assets/bo105_deck_response.png)

| Population SD over 1–11 s | Flap only, 5° | Flap + lag, 5° | Flap + lag, 2.5° | SD change on step halving |
| --- | ---: | ---: | ---: | ---: |
| Lift (N) | 1509.010 | 1508.336 | 1508.343 | +0.000462% |
| Engine power (kW) | 9.63574 | 9.20749 | 9.20662 | -0.009420% |
| Roll (deg) | 1.907066 | 1.910922 | 1.910907 | -0.000740% |
| Pitch (deg) | 1.534180 | 1.537391 | 1.537365 | -0.001674% |
| Heave (m) | 0.134878 | 0.134796 | 0.134790 | -0.004381% |

The table uses equally weighted population SD (`ddof=0`), following the supplied
comparison; it is separate from the full study's boundary-interpolated,
time-weighted statistics. All five SD changes are below 0.01% in magnitude.
The largest paired time-history RMS difference divided by the fine-run SD is
0.11745% (engine power). These checks cover this case's azimuth-step sensitivity.

The three archived trim residuals are at most 1.24e-11, with no recorded hard
failures. Projecting transmitted moments onto the instantaneous shaft normal
recovers negative shaft torque to within 2.73e-12 N m in the two coupled runs.

**Power definitions matter.** Flap-only power uses the aerodynamic shaft
moment; flap-plus-lag power uses the torque transmitted through lag springs and
dampers. Their paired power difference RMS is 61.4% of the flap-only power SD,
despite a 4.44% SD reduction. This is partly a definition/model change and must
not be interpreted as a measured aircraft power improvement.

Source: [derived histories](../examples/bo105_validation/published/deck_response.csv),
[recomputed comparison table](../examples/bo105_validation/published/deck_comparison.csv),
[source hashes and selected diagnostics](../examples/bo105_validation/published/deck_provenance.json).

## Reproduce the public material

From the repository root after installing `.[dev]`:

```bash
# Recompute all seven NASA points; no CFD dataset required.
python examples/bo105_validation/reproduce_performance.py --output runs/bo105-performance
# A shorter single-point run:
python examples/bo105_validation/reproduce_performance.py --case 18/11 --output runs/bo105-smoke
# Compare a fresh solve with the committed predictions (also run in CI):
python examples/bo105_validation/reproduce_performance.py --case 18/11 --output runs/bo105-check --verify-against examples/bo105_validation/published/performance_comparison.csv
# Rebuild the displayed PNG/SVG previews from the committed CSV evidence:
python examples/bo105_validation/make_figures.py
python -m pytest
```

The `published/` directory contains the checked-in evidence. A fresh performance
run writes a separate result directory; it does not replace the evidence
automatically. Kernel/configuration hashes identify the numerical implementation.
Reproducing the archived deck trajectories additionally requires the original
CFD and confirmed geometry; use the commands in [workflow.md](workflow.md).

The complete-study `final-gate` retains the legacy RVMD output contract.
It does not certify the new oblique variants, which require their periodic-trim,
torque-closure, model-scope and step-convergence audits described here.

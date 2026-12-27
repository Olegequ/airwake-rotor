# Changelog

## 0.2.0 — 2026-12-27

- Add the latest deck-relative oblique inflow, periodic trim and RK4 solver,
  with rigid, flap-only and coupled flap/lead-lag variants.
- Add BO-105 parameter sets, collective reference radius and reporting-scale
  overrides carried into the modal-sensitivity manifest.
- Recompute seven NASA TM-110356 rotor-performance points with frozen fitted
  parameters; publish the full comparison, including hub-moment discrepancies.
- Publish selected archived BO-105 deck-response histories and recomputed
  step-halving statistics with source provenance and author-watermarked figures.
- Keep the legacy final gate aligned with the new coupling input signature;
  explicitly limit that gate to its complete legacy-study contract.


## 0.1.0 — prepared 2026-10-24

- Extract reusable numerical and analysis modules into `airwake_rotor`.
- Add an installable package, unified command line, and synthetic coupled demo.
- Port the existing regression suite to package imports.
- Add bilingual documentation, GitHub CI, build configuration, and release scan.
- Add Olegequ author attribution and primary-figure export watermarks.
- Preserve the RVMD reference attribution and MIT notice.

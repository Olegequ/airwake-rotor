# Complete research workflow · Olegequ

The numerical kernels are reusable; this study layer retains the original
NATO-GD reference scales and output contracts. All examples below run from the
repository root after installation. Commands are written on single lines so
they also work in PowerShell.

## Input contract

Provide a contiguous sequence of CSV frames with an identical header and
identical point order in every frame. Required columns, in order:

```text
Velocity[i] (m/s),Velocity[j] (m/s),Velocity[k] (m/s),Pressure (Pa),X (m),Y (m),Z (m)
```

Use finite SI values. The strict cache reader verifies numbering, row count,
coordinates, regular Cartesian-grid structure, and finite values. Supply the
true physical `--dt`; filenames do not establish time spacing. Pressure is
present in this input schema but excluded from the velocity-only RVMD and
density model.

The default filename prefix is `流场数据_table_`; change `--prefix` to match
your export. The following commands assume `flow_2001.csv` through
`flow_4500.csv`. Replace the IDs and interval to match your own data:

```bash
airwake-rotor cache scan --source data/cfd --prefix flow_ --start-id 2001 --end-id 4500 --dt 0.0125 --report runs/input_scan.json
airwake-rotor cache build-cache --source data/cfd --cache runs/research/01_cache --prefix flow_ --start-id 2001 --end-id 4500 --dt 0.0125
airwake-rotor cache smoke --cache runs/research/01_cache --dt 0.0125
```

Cached velocities are float32, time-major memory-mapped NPY arrays. Keep cache
metadata and source data available when resuming a build. Queries outside the
stored space/time domain fail; the production reconstruction does not clip or
extrapolate.

## RVMD identification and model order

Run candidate decompositions. The example values below reproduce the original
study's *settings*, without claiming to reproduce its dataset or results:

```bash
airwake-rotor rvmd --cache-dir runs/research/01_cache --output-dir runs/research/02_rvmd_candidates/K152 --dt 0.0125 --alpha 1000 --k 152 --variables u v w --method countsketch --countsketch-rows-per-variable 256 --pod-energy-target 0.9998 --maximum-steps 30000 --tolerance 0.005 --init-frequency-max-hz 6 --compute-backend numpy --minimum-full-space-captured-energy 0.998
airwake-rotor select-k runs/research/02_rvmd_candidates/K144 runs/research/02_rvmd_candidates/K152 --output-directory runs/research/09_qa --target 0.998
```

The second command assumes **both** candidate runs exist. Run the first
command again with `--k 144` and the matching output directory before using it.
Selection evaluates convergence and full-space mean-removed residual energy.
It does not simply sum modal self-energies: RVMD modes need not be orthogonal.
Do not assume K=152 is valid for another dataset. A passing K is strictly
minimal only if the required lower candidate has also been evaluated and fails.

The coupling workflow expects the chosen artifact under
`runs/research/02_rvmd`. To create that directory by a portable, audited run,
repeat identification with the selected K and
`--output-dir runs/research/02_rvmd` (or copy the complete selected artifact,
including metadata and audits, to that location).

For exact continuation, provide `--restart-directory` pointing to the previous
identification output. `--maximum-steps` is the total sweep limit. Retain the
unsorted restart state; sorted public modes cannot replace it.

## Configure coupling

Edit `config/nato_gd_rvmd_3d.json` before coupling:

| Field | Required action |
| --- | --- |
| `study.source_data_dir` | Point to the authorized raw-frame directory |
| `study.snapshot_prefix`, frame IDs | Match the input filenames |
| `study.sample_interval_s`, status | Use verified timing and describe its provenance |
| `study.mode_count`, `rvmd.mode_count` | Set both to the selected artifact's K |
| `coordinates.initial_hub_world_m`, status | Replace the placeholder with verified CFD coordinates |
| `rotor_model.base_rotor_config` | Supply or review rotor parameters in `rotor_config.json` |
| `rotor_model.dynamic_overrides` | Review inertia, damping, and status declarations |
| `body_response` | Set the common analysis window and review control assumptions |

Relative paths in a study file resolve against the parent of its `config/`
directory. Keep the delivered `config/` layout, or call `load_study_context`
with an explicit `project_root` from Python. The model checks that all rotor
points remain inside the CFD volume and the time window is available.

```bash
airwake-rotor study --config config/nato_gd_rvmd_3d.json
airwake-rotor couple --config config/nato_gd_rvmd_3d.json --modal-sensitivity --workers 1
airwake-rotor statistics --config config/nato_gd_rvmd_3d.json
```

Use `--allow-provisional` only for exploratory configurations with an inferred
hub position; it retains provisional metadata. It does not resolve the missing
geometry confirmation or relax space/time boundaries. For a smoke run, inspect
`couple --help` for rotor, stage and time-limit options. Full research runs can
be expensive.

### BO-105 comparison in the translating deck frame

The ship advances at constant speed, and the rotorcraft matches its mean
longitudinal motion while holding station over the deck. Use CFD velocities
already expressed in the deck frame. They set the airspeed at the rotor, so
the ship speed does not enter separately as another velocity correction.

Run the command below with `legacy`, `oblique-rigid`, `oblique-flap` or `oblique-flap-lag` in
place of `<model>` and use one output directory per model. For a 152-mode
artifact, stages 52 and 152 select the lowest-frequency 100 modes and the
mean field. The original CFD benchmark is included automatically.

```bash
airwake-rotor couple --config config/nato_gd_rvmd_3d.json --rotor BO-105 --rotor-parameters config/bo105.json --dynamics-model <model> --rvmd-dir runs/research/02_rvmd --output-dir runs/bo105/<model> --stages 52,152 --strouhal-reference-length-m 19.1 --maximum-azimuth-step-deg 5
```

The three oblique models use a shared reference-inflow and periodic-trim
formulation and RK4. The flap model additionally integrates one independent
equivalent-hinge mode per blade, using the parameters in `config/bo105.json`.
Rerun the trim once per configuration and model. Each comparison input then
uses the same trim and initial blade phase within that model. Run with the
same reporting length for each comparison. `--strouhal-reference-length-m`
rescales the reported frequencies from Hz while reusing the RVMD artifact.
When producing a modal-sensitivity manifest, the coupling command records
both reference scales. The sensitivity command uses those scales for its
ship-based frequency axis.

To use the BO-105 rotor calibrated against NASA TM-110356, pass
`--rotor-parameters config/bo105_low_speed.json --dynamics-model oblique-flap`
or select `oblique-flap-lag` for coupled blade motion.
This configuration uses the published collective datum at $0.7R$, the
specified precone, and equivalent lift and profile drag parameters fitted
to four full-scale points at 19.7–30.6 knots. The fit uses thrust at the
tabulated controls and shaft power at matched thrust. The coupling command
uses the CFD velocity field for the operating condition.

### Coupled flap and lead-lag

The coupled option requires explicit flap_mode and lag_mode entries.
The two BO-105 configurations use the calculated rotating lag frequency
0.74/rev and the assumed structural damping ratio 0.03 in
[NASA TM-73262, printed p. 2](https://ntrs.nasa.gov/api/citations/19770020161/downloads/19770020161.pdf#page=4).
Here damping applies to lag only to retain the flap-only structural convention.
Use rotor-specific parameters for other hubs and damping systems.

For each blade let $b$ denote flap and $z$ the in-plane angle positive in
the direction of rotation. Primes denote derivatives with respect to shaft
phase. The actual blade azimuth is the indexed shaft phase plus $z$.
Let $s=\sin b$, $c=\cos b$, $u=1+z'$ and $h$ be the body angular velocity
projected along the flapped span and divided by $\Omega$. Both centred
equivalent hinges share inertia $I$. Project aerodynamic and gravity moments
onto the flap normal and $c$ times the tangent to obtain $Q_b,Q_z$.
At fixed shaft speed, the equations are

$$
b''=Q_b/(I\Omega^2)-(\nu_b^2-1)(b-b_{\rm pre})-s c u^2-2 c u h,
$$

$$
z''=\frac{Q_z/(I\Omega^2)-\nu_z^2 z-2 d_z\nu_z z'}{c^2}
     +\frac{2 b'(s u+h)}{c}.
$$

The rotor state contains three inflow states followed by four per-blade
blocks $b,b',z,z'$. The periodic trim solves for all states and collective.
The CSV records blade angles in degrees and relative rates in degrees per
second. Each section uses the instantaneous azimuth, projected disk radius
and tangential speed $r\Omega u c$. Shaft power uses the axial torque
transmitted through lag springs and dampers. Aerodynamic disk moments drive
the inflow. Their axial component can differ instantaneously from transmitted
torque as the blades store angular momentum.

The equations retain first-order body-rate transport. They omit hub and
body angular acceleration forcing, blade inertial shear, elastic torsion
and higher bending modes. The prescribed yaw, shaft speed and constrained
body motion limit interpretation to forced responses. Ground resonance
and drivetrain stability lie outside this model's scope.

## Sensitivity and plots

```bash
airwake-rotor sensitivity --case-manifest runs/research/05_statistics/modal_sensitivity_case_manifest.csv --rvmd-dir runs/research/02_rvmd --analysis-config config/normalized_modal_sensitivity.json --output-dir runs/research/05_statistics/normalized_modal_sensitivity
airwake-rotor plot-sensitivity --mode-sensitivity runs/research/05_statistics/normalized_modal_sensitivity/mode_sensitivity_long.csv --diameter-metrics runs/research/05_statistics/normalized_modal_sensitivity/diameter_frequency_metrics.csv --output-directory runs/research/06_figures/normalized_modal_sensitivity --dpi 600
airwake-rotor stability --config config/nato_gd_rvmd_3d.json
airwake-rotor numerical-qa --config config/nato_gd_rvmd_3d.json --workers 1
airwake-rotor plot-results --config config/nato_gd_rvmd_3d.json
airwake-rotor render-gifs --config config/nato_gd_rvmd_3d.json --frames 200 --fps 10 --workers 1
airwake-rotor audit-gifs --config config/nato_gd_rvmd_3d.json
airwake-rotor final-gate --config config/nato_gd_rvmd_3d.json
```

Main plots from `plot-results` and `plot-sensitivity` carry a small `Olegequ`
watermark. Source CSVs and arrays are unchanged. GIF generation retains the
original visualization implementation.

Time-weighted statistics use interpolation at exact analysis-window boundaries.
The final output gate expects the *complete* study output tree, including the
required sensitivity and figure artifacts. A short demo is not a passing
production gate.

## DMD comparison

The DMD path consumes the RVMD precompression artifacts and the same validated
velocity cache. It retains complex-conjugate quadratures together as physical
groups. The portable execution path is:

```bash
airwake-rotor dmd --rvmd-artifact runs/research/02_rvmd --cache runs/research/01_cache --output runs/dmd/02_dmd --backend numpy --energy-target 0.998
airwake-rotor couple-dmd --config config/nato_gd_dmd_3d_coupling.json --workers 1
```

Before coupling DMD, replace the illustrative `decomposition.mode_count` and
`real_quadrature_component_count` in the overlay with your artifact's audited
values. The GPU cuBLAS implementation currently loads Windows CUDA libraries;
explicit CUDA use needs the appropriate `--cuda-bin` directory.

## Output layout

`runs/research/` contains provenance, velocity cache, RVMD artifacts, trim,
time-history CSVs, statistics, figures, GIFs, the figure manual and QA reports.
Outputs are ignored by Git. Metadata signatures depend on code and paths;
moving the package or changing source/configuration can invalidate an old
resume signature. Regenerate affected results after such changes.

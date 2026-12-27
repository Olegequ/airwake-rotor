# Copyright (c) 2026 Olegequ.
"""Compare BO-105 periodic rotor loads with NASA TM-110356, Appendix C."""

import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import root

from airwake_rotor import deck_relative_rotor
from airwake_rotor.deck_relative_rotor import DeckRelativeRotor, FlapMode
from airwake_rotor.nonlinear_blade_element import (
    AerodynamicDomainLimits,
    BladeElementParameters,
    radial_element_centres_and_widths,
)
from airwake_rotor.nonlinear_rotorcraft_dynamics import (
    DynamicInflowParameters,
    NearHoverPittPetersInflow,
    rk4_step,
)


HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "config/bo105_low_speed.json"
FEET_TO_METRES = 0.3048
KNOTS_TO_MPS = 1852 / 3600
SLUGS_TO_KG = 14.59390294
MEASUREMENTS = (
    "ct_over_sigma",
    "cp_over_sigma",
    "wind_lift_over_sigma",
    "wind_propulsive_force_over_sigma",
    "shaft_propulsive_force_over_sigma",
    "shaft_hub_roll_moment_over_sigma",
    "shaft_hub_pitch_moment_over_sigma",
)


def prepare_rotor(case, configuration, flapping, axial_gradient):
    radius = 16.11 * FEET_TO_METRES
    tip_speed = case["tip_speed_ft_s"] * FEET_TO_METRES
    density = case["density_slug_ft3"] * SLUGS_TO_KG / FEET_TO_METRES**3
    alpha = math.radians(case["shaft_tilt_deg"])
    normal = np.array([math.sin(alpha), 0.0, math.cos(alpha)])
    wind = np.array([case["wind_kt"] * KNOTS_TO_MPS, 0.0, 0.0])
    downstream = np.array([math.cos(alpha), 0.0, -math.sin(alpha)])
    gradient = wind[0] / radius * (
        axial_gradient[0] * downstream + np.array([0.0, axial_gradient[1], 0.0])
    )

    def flow(_time, points):
        return wind + (points @ gradient)[..., None] * normal

    # The first solver azimuth axis is downwind projected into the shaft plane.
    # TM-110356 gives -A1S*cos(psi-10°) - B1S*sin(psi-10°).
    a1s, b1s = case["a1s_deg"], case["b1s_deg"]
    cp, sp = math.cos(math.radians(10)), math.sin(math.radians(10))
    blade = BladeElementParameters.from_mapping(
        dict(configuration, diameter_m=2 * radius, mean_chord_m=0.886 * FEET_TO_METRES,
             rpm=tip_speed / radius * 60 / (2 * math.pi),
             collective_deg=case["collective_deg"],
             cyclic_cos_deg=-a1s * cp + b1s * sp,
             cyclic_sin_deg=-a1s * sp - b1s * cp),
        speed_of_sound_mps=tip_speed / case["tip_mach"],
        domain_limits=AerodynamicDomainLimits(action="report", reverse_flow_action="report"),
    )
    force_scale = density * blade.blade_count * blade.chord_m * radius * tip_speed**2
    target = case["measured"]["ct_over_sigma"] * force_scale
    inflow = NearHoverPittPetersInflow(DynamicInflowParameters(
        radius_m=radius, omega_radps=blade.omega_radps, density_kgpm3=density,
        reference_thrust_N=target, reference_hub_aero_moment_disk_Nm=np.zeros(3),
    ))
    radii, widths = radial_element_centres_and_widths(blade, 24)
    base = SimpleNamespace(
        blade_parameters=blade, density_kgpm3=density, trim=SimpleNamespace(weight_N=target),
        inflow_model=inflow, nominal_cg_world_m=np.zeros(3), initial_phase_rad=0.0,
        rotor_axis_body=normal, radii_m=radii, widths_m=widths,
        body_parameters=SimpleNamespace(hub_from_cg_body_m=np.zeros(3), gravity_mps2=9.80665),
    )
    flap = None
    if flapping:
        mode = configuration["flap_mode"]
        flap = FlapMode.from_lock_number(
            blade, mode.get("reference_density_kgpm3", density),
            mode["lock_number"], mode["frequency_per_rev"],
            precone_deg=mode.get("precone_deg", 0.0),
            reference_lift_slope_per_rad=mode.get("reference_lift_slope_per_rad"),
        )
    rotor = DeckRelativeRotor(base, flow, flap)
    geometry = rotor.geometry(rotor.nominal_body, 0.0)
    np.testing.assert_allclose(geometry.e1_world, [math.cos(alpha), 0.0, -math.sin(alpha)])
    np.testing.assert_allclose(geometry.e2_world, [0.0, 1.0, 0.0])
    return rotor, flow, geometry, force_scale


def periodic_loads(
    case, configuration, flapping, steps, match_thrust, *,
    axial_gradient=(0.0, 0.0), audit_diagnostics=True,
):
    rotor, flow, geometry, force_scale = prepare_rotor(case, configuration, flapping, axial_gradient)
    period = 2 * math.pi / rotor.omega
    dt = period / steps
    n = rotor.state_size
    axis = geometry.normal_world
    nominal_blade = rotor.blade

    def ode(t, state):
        derivative, force, _, moment, _, _, _, _ = rotor.evaluate(
            t, state[:n], rotor.nominal_body, flow
        )
        return np.r_[derivative, force, moment]

    def orbit(initial, collective):
        rotor.blade = replace(nominal_blade, collective_deg=collective)
        state = np.r_[initial, np.zeros(6)]
        for i in range(steps):
            state = rk4_step(ode, i * dt, state, dt)
        return state[:n] - initial, state[n:] / period

    def unpack(trial):
        if match_thrust:
            return trial[:n], float(math.degrees(trial[-1]))
        return trial, nominal_blade.collective_deg

    def residual(trial):
        orbit_error, loads = orbit(*unpack(trial))
        if match_thrust:
            return np.r_[orbit_error, (loads[:3] @ axis - rotor.weight) / rotor.weight]
        return orbit_error

    guess = np.zeros(n + int(match_thrust))
    guess[0] = rotor.inflow.lambda_ref
    if match_thrust:
        guess[-1] = math.radians(nominal_blade.collective_deg + 2.0)
    solution = root(residual, guess, method="hybr", options={"xtol": 1e-9})
    closure = float(np.max(np.abs(residual(solution.x))))
    if closure > 1e-8:
        raise RuntimeError(f"{case['id']}: shooting residual {closure}: {solution.message}")
    initial, collective = unpack(solution.x)
    _, loads = orbit(initial, collective)
    force, moment = loads[:3], loads[3:]
    shaft_power = float(-(moment @ axis) * rotor.omega)
    moment_scale = force_scale * rotor.blade.radius_m
    maximum_flags = {}
    state = np.r_[initial, np.zeros(6)]
    for i in range(steps if audit_diagnostics else 0):
        diagnostic = rotor.evaluate(i * dt, state[:n], rotor.nominal_body, flow)[5].diagnostics
        for name in ("cl_saturation_count", "reverse_flow_count", "alpha_domain_violation_count",
                     "mach_domain_violation_count", "reynolds_domain_violation_count"):
            maximum_flags[name] = max(maximum_flags.get(name, 0), int(getattr(diagnostic, name)))
        state = rk4_step(ode, i * dt, state, dt)
    return {
        "ct_over_sigma": (force @ axis) / force_scale,
        "cp_over_sigma": shaft_power / (force_scale * rotor.tip_speed),
        "wind_lift_over_sigma": force[2] / force_scale,
        "wind_propulsive_force_over_sigma": -force[0] / force_scale,
        "shaft_propulsive_force_over_sigma": -(force @ geometry.e1_world) / force_scale,
        # In these wind axes x points aft, so right-wing-down is -Mx.
        "shaft_hub_roll_moment_over_sigma": -(moment @ geometry.e1_world) / moment_scale,
        "shaft_hub_pitch_moment_over_sigma": (moment @ geometry.e2_world) / moment_scale,
        "shaft_power_kw": shaft_power / 1000,
        "mean_shaft_thrust_kn": (force @ axis) / 1000,
        "collective_deg_in_model": collective,
        "model_cyclic_cos_deg": rotor.blade.cyclic_cos_deg,
        "model_cyclic_sin_deg": rotor.blade.cyclic_sin_deg,
        "disk_mu": rotor.inflow.mu,
        "disk_mu_z": rotor.inflow.mu_z,
        "closure_residual": closure,
        "maximum_flags_per_phase": maximum_flags,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "runs/bo105-performance")
    parser.add_argument("--steps", type=int, default=72, help="azimuth steps per revolution; 72 is 5 degrees")
    parser.add_argument("--case", action="append", dest="case_ids")
    parser.add_argument("--verify-against", type=Path, help="compare recomputed predictions with a committed evidence CSV")
    args = parser.parse_args()
    if args.steps < 36:
        parser.error("use at least 36 azimuth steps per revolution")
    reference = json.loads((HERE / "reference_points.json").read_text(encoding="utf-8"))
    configuration = json.loads(args.config.read_text(encoding="utf-8"))
    cases = reference["cases"]
    if args.case_ids:
        unknown = set(args.case_ids) - {case["id"] for case in cases}
        if unknown:
            parser.error("unknown case IDs: " + ",".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in args.case_ids]
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons, checks = [], []
    for case in cases:
        for treatment, matched in [("tabulated_controls", False), ("matched_thrust", True)]:
            result = periodic_loads(case, configuration, True, args.steps, matched)
            checks.append(dict(case=case["id"], role=case["role"], treatment=treatment,
                               residual=result["closure_residual"],
                               diagnostics=result["maximum_flags_per_phase"]))
            for metric in MEASUREMENTS:
                measured, predicted = case["measured"][metric], float(result[metric])
                comparisons.append(dict(case=case["id"], role=case["role"],
                    model="calibrated_rotor", treatment=treatment, metric=metric,
                    measured=measured, predicted=predicted, difference=predicted-measured,
                    imposed=matched and metric=="ct_over_sigma"))
            print(case["id"], treatment, "closed", result["closure_residual"], flush=True)
    with (args.output / "performance_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    if args.verify_against:
        import pandas as pd
        keys = ["case", "treatment", "metric"]
        expected = pd.read_csv(args.verify_against).set_index(keys)
        observed = pd.DataFrame(comparisons).set_index(keys)
        expected = expected.loc[observed.index]
        np.testing.assert_allclose(observed[["measured", "predicted"]],
                                   expected[["measured", "predicted"]], rtol=2e-5, atol=1e-9)
        print("Recomputed predictions match the published evidence", flush=True)
    kernel = Path(deck_relative_rotor.__file__)
    audit = dict(source=reference["source"], model="oblique-flap; uniform tunnel inflow",
        azimuth_step_deg=360/args.steps, run_checks=checks,
        rotor_kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
        rotor_config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        source_hash_normalization="UTF-8, universal LF, one final newline",
        rotor_config_normalized_sha256=hashlib.sha256((args.config.read_text(encoding="utf-8").rstrip()+"\n").encode()).hexdigest(),
        kernel_sources_normalized_sha256={
            name:hashlib.sha256((kernel.with_name(name).read_text(encoding="utf-8").rstrip()+"\n").encode()).hexdigest()
            for name in ["deck_relative_rotor.py", "nonlinear_blade_element.py", "nonlinear_rotorcraft_dynamics.py"]},
        note="Fixed existing fitted parameters; no refitting. Matched-thrust CT is imposed, not a validation prediction.")
    (args.output / "performance_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

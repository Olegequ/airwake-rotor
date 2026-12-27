import math
from types import SimpleNamespace

import numpy as np
import pytest

from airwake_rotor.deck_relative_rotor import (
    DeckRelativeRotor, FlapMode, LagMode, SkewedInflow, coupled_blade_rhs, momentum_induced_ratio,
)
from airwake_rotor.nonlinear_blade_element import (
    BladeElementParameters,
    radial_element_centres_and_widths,
)


@pytest.mark.parametrize("mu", [0.0, 0.06, 0.12, 0.25])
def test_momentum_recovers_edgewise_analytic_solution(mu):
    ct = 0.006
    expected = ct / math.sqrt(2 * (math.hypot(mu**2, ct) + mu**2))
    assert momentum_induced_ratio(ct, mu, 0.0) == pytest.approx(expected, abs=1e-12)


def test_oblique_inflow_rotates_with_mean_disk_air_velocity():
    ct, tip_speed, omega = 0.006, 218.0, 44.4
    apparent_mass = np.diag([128 / (75 * np.pi), 64 / (45 * np.pi), 64 / (45 * np.pi)])
    external = np.array([13.0, -0.45, -3.65])
    model = SkewedInflow.from_reference(ct, external, tip_speed, apparent_mass)
    vt = math.hypot(model.mu, model.mu_z + model.lambda_ref)
    assert 2 * model.lambda_ref * vt == pytest.approx(ct, abs=1e-12)

    angle = math.radians(37)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    disk_rotation, state_rotation = np.eye(3), np.eye(3)
    disk_rotation[:2, :2] = rotation
    state_rotation[1:, 1:] = rotation
    rotated_external = disk_rotation @ external
    rotated_model = SkewedInflow.from_reference(ct, rotated_external, tip_speed, apparent_mass)
    state = np.array([model.lambda_ref, 0.008, -0.003])
    loads = np.array([ct, -0.0004, 0.0002])
    reference_rhs = model.rhs(state, loads, external, tip_speed, omega)
    rotated_rhs = rotated_model.rhs(
        state_rotation @ state, state_rotation @ loads, rotated_external, tip_speed, omega
    )
    np.testing.assert_allclose(rotated_rhs, state_rotation @ reference_rhs, atol=1e-12)


@pytest.fixture
def rotor_base():
    blade = BladeElementParameters(
        blade_count=4, radius_m=4.9, root_cutout_fraction=0.18, chord_m=0.27,
        omega_radps=44.0, collective_deg=13.0, twist_deg=-8.0, cd0=0.012,
        cl_alpha_per_rad=6.1, cl_max=1.35, cyclic_cos_deg=1.0,
    )
    radii, widths = radial_element_centres_and_widths(blade, 16)
    apparent_mass = np.diag([128 / (75 * np.pi), 64 / (45 * np.pi), 64 / (45 * np.pi)])
    base = SimpleNamespace(
        blade_parameters=blade, density_kgpm3=1.225,
        trim=SimpleNamespace(weight_N=21500.0), radii_m=radii, widths_m=widths,
        initial_phase_rad=0.1, nominal_cg_world_m=np.zeros(3),
        body_parameters=SimpleNamespace(hub_from_cg_body_m=np.zeros(3), gravity_mps2=9.80665),
        rotor_axis_body=np.array([0.0, 0.0, 1.0]),
        inflow_model=SimpleNamespace(apparent_mass_matrix=apparent_mass),
    )

    def flow(_time, points):
        return np.broadcast_to([12.0, 0.0, -2.0], points.shape)

    return base, flow


def test_oblique_rhs_nondimensionalizes_disk_moments_with_rotor_radius(rotor_base):
    base, flow = rotor_base
    blade = base.blade_parameters
    rotor = DeckRelativeRotor(base, flow)
    state = np.array([rotor.inflow.lambda_ref, 0.004, -0.001])
    derivative, force, moment, _, geometry, _, wind, _ = rotor.evaluate(
        0.0, state, rotor.nominal_body, flow
    )
    assert np.linalg.norm(moment[:2]) > 10.0
    forcing = np.array([
        force @ geometry.normal_world,
        -(moment @ geometry.e2_world) / blade.radius_m,
        (moment @ geometry.e1_world) / blade.radius_m,
    ]) / rotor.scale
    expected = rotor.inflow.rhs(state, forcing, wind, rotor.tip_speed, rotor.omega)
    np.testing.assert_allclose(derivative, expected, atol=1e-12)


@pytest.mark.parametrize("freq, damping", [(0, 0.03), (0.74, -0.1), (np.nan, 0), (0.74, np.inf)])
def test_invalid_lag_parameters(freq, damping):
    with pytest.raises(ValueError):
        LagMode(freq, damping)


def test_rotating_frame_energy_and_dissipation():
    flap = FlapMode(50.0, 15.0, 1.12, 0.04)
    lag = LagMode(0.74, 0.03)
    omega = 44.0
    b, bp, z, zp = np.array([[0.21, -0.16], [0.17, -0.06], [-0.04, 0.06], [-0.22, 0.11]])
    qb, qz = np.array([245.0, -143.0]), np.array([-450.0, 251.0])
    derivative, (spring, torque) = coupled_blade_rhs(
        flap, lag, omega, b, bp, z, zp, qb, qz, np.zeros(2)
    )
    # d(T_rot + V_elastic - centrifugal potential)/dt equals applied
    # generalized power minus lag damper loss, independently for each blade.
    _, bpp, _, zpp = np.split(derivative / omega, 4)
    scale = flap.inertia_kgm2 * omega**2
    c, s = np.cos(b), np.sin(b)
    energy_rate = (scale * (bp * bpp + c**2 * zp * zpp + s * c * bp * (1 - zp**2))
                   + spring * bp + scale * lag.frequency_per_rev**2 * z * zp)
    dissipation = scale * 2 * lag.damping_ratio * lag.frequency_per_rev * zp**2
    np.testing.assert_allclose(energy_rate, qb * bp + qz * zp - dissipation, atol=1e-10)
    np.testing.assert_allclose(torque * zp, scale * lag.frequency_per_rev**2 * z * zp + dissipation)


def test_lag_restoring_torque_and_flap_coriolis():
    flap = FlapMode(30, 10, 1.12)
    lag = LagMode(0.74, 0.03)
    zeros = np.zeros(2)
    b = np.array([0.0, 0.12])
    bp = np.array([0.0, 0.1])
    z = np.array([-0.02, 0.0])
    (derivative, _) = coupled_blade_rhs(flap, lag, 40, b, bp, z, zeros, zeros, zeros, zeros)
    lag_accel = np.split(derivative / 40, 4)[3]
    assert lag_accel[0] == pytest.approx(-0.74**2 * z[0])
    assert lag_accel[1] == pytest.approx(2 * np.tan(b[1]) * bp[1])


def test_stationary_flat_blades_recover_flap_loads_with_free_lag(rotor_base):
    base, flow = rotor_base
    flap = FlapMode(150, 45, 1.12)
    flap_only = DeckRelativeRotor(base, flow, flap)
    coupled = DeckRelativeRotor(base, flow, flap, LagMode(0.74, 0.03))
    x = np.zeros(coupled.state_size)
    x[0] = coupled.inflow.lambda_ref
    for rotor, size in [(DeckRelativeRotor(base, flow), 3), (flap_only, 11), (coupled, 19)]:
        assert rotor.state_size == size
    first = flap_only.evaluate(0.1, x[:11], flap_only.nominal_body, flow)
    second = coupled.evaluate(0.1, x, coupled.nominal_body, flow)
    np.testing.assert_allclose(second[0][:11], first[0], atol=1e-10)
    np.testing.assert_allclose(second[1:3], first[1:3], atol=1e-9)
    # A relaxed hinge initially accelerates under disk drag without
    # instantly transmitting the aerodynamic moment to the shaft.
    assert second[5].shaft_torque_Nm == pytest.approx(0)
    assert np.sum(second[0][-4:]) < 0


def test_lag_updates_geometry_and_shaft_load_without_double_counting(rotor_base):
    base, flow = rotor_base
    flap, lag = FlapMode(150, 45, 1.12), LagMode(0.74, 0.03)
    with pytest.raises(ValueError, match="requires a flap"):
        DeckRelativeRotor(base, flow, None, lag)
    rotor = DeckRelativeRotor(base, flow, flap, lag)
    assert rotor.state_size == 19
    x = np.zeros(19)
    x[0] = rotor.inflow.lambda_ref
    beta, beta_prime, zeta, zeta_prime = np.split(x[3:], 4)
    beta[:] = [0.04, 0.02, 0.01, 0.03]
    zeta[:] = [-0.02, -0.01, 0.0, -0.003]
    zeta_prime[1], beta_prime[2] = 0.02, 0.01
    dx, force, moment, transmitted, geom, loads, _, _ = rotor.evaluate(0, x, rotor.nominal_body, flow)
    expected = flap.inertia_kgm2 * rotor.omega**2 * np.sum(
        lag.frequency_per_rev**2 * zeta + 2 * lag.damping_ratio * lag.frequency_per_rev * zeta_prime
    )
    assert transmitted @ geom.normal_world == pytest.approx(expected)
    assert loads.shaft_torque_Nm == pytest.approx(-expected)
    assert loads.shaft_torque_Nm != pytest.approx(-moment @ geom.normal_world)
    np.testing.assert_allclose(force, loads.element_force_world_N.sum(axis=(0, 1)))
    np.testing.assert_allclose(moment, np.cross(geom.points_world_m - geom.hub_world_m,
                                              loads.element_force_world_N).sum(axis=(0, 1)))
    h = 1e-7
    def points(t):
        return rotor.evaluate(t, x + t * dx, rotor.nominal_body, flow)[4].points_world_m
    np.testing.assert_allclose(geom.blade_point_velocity_world_mps,
                               (points(h) - points(-h)) / (2*h), atol=1e-7)

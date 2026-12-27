# Copyright (c) 2026 Olegequ.
"""Deck-relative rotor dynamics with oblique inflow and optional flap and lead-lag.

The existing shaft-plane BEM polar and constrained body/controller are reused.
The first bending modes use centred equivalent hinges and shared blade inertia.
"""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import brentq, root

from .nonlinear_blade_element import (
    element_relative_velocity_world,
    integrate_blade_element_loads,
)
from .nonlinear_rotorcraft_dynamics import (
    BodyLoads,
    DynamicsDiagnostics,
    body_angular_velocity,
    moving_tilted_disk_geometry,
    rigid_body_3dof_rhs,
    rk4_step,
    rotation_body_to_world,
)


def momentum_induced_ratio(ct, mu, mu_z):
    """Positive solution on the normal-working branch, with downwash positive."""
    if ct <= 0 or mu < 0 or not np.all(np.isfinite([ct, mu, mu_z])):
        raise ValueError("Require positive thrust and finite advance ratios")
    lower = max(0.0, -mu_z)
    if 2.0 * lower * mu >= ct:
        raise ValueError("The specified flow is outside the normal-working branch")
    upper = lower + 2.0 * math.sqrt(ct / 2.0)
    return brentq(lambda value: 2.0 * value * math.hypot(mu, mu_z + value) - ct,
                  lower, upper, xtol=1e-14)


@dataclass(frozen=True)
class SkewedInflow:
    """Pitt–Peters influence matrix frozen in the mean wake direction."""
    lambda_ref: float
    mu: float
    mu_z: float
    skew_rad: float
    harmonic_speed: float
    inverse_influence: np.ndarray
    apparent_mass: np.ndarray

    @classmethod
    def from_reference(cls, ct, flow_disk, tip_speed, apparent_mass):
        parallel = np.asarray(flow_disk[:2]) / tip_speed
        mu = float(np.linalg.norm(parallel))
        mu_z = float(-flow_disk[2] / tip_speed)
        induced = momentum_induced_ratio(ct, mu, mu_z)
        axial = mu_z + induced
        vt = math.hypot(mu, axial)
        cos_skew = axial / vt
        skew = math.atan2(mu, axial)
        skew_coupling = (15.0 * math.pi / 64.0) * math.tan(skew / 2.0)
        influence = np.array([
            [0.5, -skew_coupling, 0.0],
            [skew_coupling, 4.0 * cos_skew / (1.0 + cos_skew), 0.0],
            [0.0, 0.0, 4.0 / (1.0 + cos_skew)],
        ])
        rotation = np.eye(3)
        if mu > 0.0:
            x, y = parallel / mu
            rotation[1:, 1:] = [[x, -y], [y, x]]
        return cls(induced, mu, mu_z, skew, vt + induced * axial / vt,
                   rotation @ np.linalg.inv(influence) @ rotation.T,
                   np.diag(apparent_mass))

    def rhs(self, state, loads, external_disk, tip_speed, omega):
        axial = state[0] - external_disk[2] / tip_speed
        if state[0] <= 0.0 or axial <= 0.0:
            raise ValueError("Oblique inflow left the normal-working branch")
        vt = math.hypot(np.linalg.norm(external_disk[:2]) / tip_speed, axial)
        mass_flow = np.array([vt, self.harmonic_speed, self.harmonic_speed])
        return omega * (loads - mass_flow * (self.inverse_influence @ state)) / self.apparent_mass


@dataclass(frozen=True)
class FlapMode:
    inertia_kgm2: float
    first_mass_moment_kgm: float
    frequency_per_rev: float
    precone_rad: float = 0.0

    @classmethod
    def from_lock_number(
        cls, blade, density, lock_number, frequency_per_rev, *,
        precone_deg=0.0, reference_lift_slope_per_rad=None,
    ):
        reference_slope = (blade.cl_alpha_per_rad if reference_lift_slope_per_rad is None
                           else reference_lift_slope_per_rad)
        values = [density, lock_number, frequency_per_rev, precone_deg, reference_slope]
        if not np.all(np.isfinite(values)) or (
            min(density, lock_number, reference_slope) <= 0
            or frequency_per_rev < 1 or abs(precone_deg) >= 90
        ):
            raise ValueError("Invalid Lock-number references, flap frequency or precone")
        radius = blade.radius_m
        inertia = density * reference_slope * blade.chord_m * radius**4 / lock_number
        # Equivalent uniform full-span mass distribution, distinct from root cutout.
        return cls(inertia, 1.5 * inertia / radius, frequency_per_rev, math.radians(precone_deg))


@dataclass(frozen=True)
class LagMode:
    """Equivalent in-plane mode. Positive zeta leads the rotating blade station."""
    frequency_per_rev: float
    damping_ratio: float

    def __post_init__(self):
        if (not math.isfinite(self.frequency_per_rev) or self.frequency_per_rev <= 0
                or not math.isfinite(self.damping_ratio) or self.damping_ratio < 0):
            raise ValueError("Require positive lag frequency and nonnegative lag damping")


def coupled_blade_rhs(mode, lag, omega, beta, beta_prime, zeta, zeta_prime,
                      flap_load, lag_load, shaft_rate_span):
    """Time derivatives, with primes denoting differentiation w.r.t. shaft phase.

    Loads in Nm include aerodynamics and gravity. Project onto the flap normal
    and cos(beta) times the tangent. Retain first-order body-rate transport,
    neglecting hub and body angular accelerations as in the flap-only model.
    """
    c, s = np.cos(beta), np.sin(beta)
    if np.any(np.abs(beta) >= math.pi / 2 - 1e-6):
        raise ValueError("Flap angle outside the centred-hinge working range")
    speed = 1.0 + zeta_prime
    scale = mode.inertia_kgm2 * omega**2
    flap_spring = (mode.frequency_per_rev**2 - 1.0) * (beta - mode.precone_rad)
    lag_reaction = (lag.frequency_per_rev**2 * zeta
                    + 2.0 * lag.damping_ratio * lag.frequency_per_rev * zeta_prime)
    spin = shaft_rate_span / omega
    beta_second = (flap_load / scale - flap_spring - s * c * speed**2
                   - 2.0 * c * speed * spin)
    zeta_second = ((lag_load / scale - lag_reaction) / c**2
                   + 2.0 * beta_prime * (s * speed + spin) / c)
    return omega * np.concatenate((beta_prime, beta_second, zeta_prime, zeta_second)), (
        scale * flap_spring, scale * lag_reaction
    )


class DeckRelativeRotor:
    """Three constrained rigid-body DoFs and a periodically trimmed rotor."""

    def __init__(self, legacy_model, mean_flow, flap_mode=None, lag_mode=None):
        if lag_mode is not None and flap_mode is None:
            raise ValueError("The coupled lead-lag model requires a flap mode")
        self.base = legacy_model
        self.flap_mode = flap_mode
        self.lag_mode = lag_mode
        self.blade = legacy_model.blade_parameters
        self.diagnostics = DynamicsDiagnostics()
        self.omega = self.blade.omega_radps
        self.tip_speed = self.omega * self.blade.radius_m
        self.weight = legacy_model.trim.weight_N
        self.blade_offsets = 2.0 * math.pi * np.arange(self.blade.blade_count) / self.blade.blade_count
        self.scale = (legacy_model.density_kgpm3 * math.pi * self.blade.radius_m**2
                      * self.tip_speed**2)
        self.nominal_body = np.zeros(6)
        mode_count = int(flap_mode is not None) + int(lag_mode is not None)
        self.state_size = 3 + 2 * self.blade.blade_count * mode_count
        angles = np.arange(8) * (2.0 * math.pi / 8)
        # Three equal-area annuli, eight equally spaced azimuths per annulus.
        radii = self.blade.radius_m * np.sqrt((np.arange(3) + 0.5) / 3.0)
        self.disk_xy = (radii[:, None, None]
                        * np.column_stack([np.cos(angles), np.sin(angles)])[None, :, :]).reshape(-1, 2)
        geom = self.geometry(self.nominal_body, 0.0)
        self.reference_external_disk = self.external_disk(mean_flow, 0.0, geom, self.nominal_body)
        self.inflow = SkewedInflow.from_reference(
            self.weight / self.scale, self.reference_external_disk, self.tip_speed,
            legacy_model.inflow_model.apparent_mass_matrix
        )

    def geometry(self, body, time_s):
        base = self.base
        return moving_tilted_disk_geometry(
            body, base.nominal_cg_world_m, base.body_parameters.hub_from_cg_body_m,
            base.rotor_axis_body, base.radii_m, self.blade.blade_count,
            base.initial_phase_rad + self.omega * time_s, self.omega
        )

    def external_disk(self, flow, time_s, geometry, body):
        basis = self.basis(geometry)
        arms = self.disk_xy @ basis[:2]
        velocity = flow(time_s, geometry.hub_world_m + arms)
        cg = self.base.nominal_cg_world_m + np.array([0.0, 0.0, body[0]])
        rotation = rotation_body_to_world(body[2], body[3])
        angular = rotation @ body_angular_velocity(body[2], body[4], body[5])
        hub_velocity = np.array([0.0, 0.0, body[1]]) + np.cross(
            angular, geometry.hub_world_m - cg
        )
        return basis @ (np.mean(velocity, axis=0) - hub_velocity)

    @staticmethod
    def basis(geometry):
        return np.array([geometry.e1_world, geometry.e2_world, geometry.normal_world])

    def evaluate(self, time_s, rotor_state, body, flow):
        if np.shape(rotor_state) != (self.state_size,):
            raise ValueError("Unexpected rotor state size for selected blade dynamics")
        geom = self.geometry(body, time_s)
        normal, radial, tangent = geom.normal_world, geom.radial_world, geom.tangential_world
        cg = self.base.nominal_cg_world_m + np.array([0.0, 0.0, body[0]])
        rotation = rotation_body_to_world(body[2], body[3])
        angular = rotation @ body_angular_velocity(body[2], body[4], body[5])
        translation = np.array([0.0, 0.0, body[1]])
        azimuth = self.base.initial_phase_rad + self.omega * time_s + self.blade_offsets
        radius = self.base.radii_m[None, :, None]
        if self.lag_mode is not None:
            beta, rate_scaled, zeta, lag_rate = np.split(rotor_state[3:], 4)
            azimuth += zeta
            radial = np.cos(azimuth[:, None]) * geom.e1_world + np.sin(azimuth[:, None]) * geom.e2_world
            tangent = np.cross(normal, radial)
            # Flat reference geometry for the BEM polar, at the actual azimuth.
            geom = replace(geom, radial_world=radial, tangential_world=tangent,
                           points_world_m=geom.hub_world_m + radius * radial[:, None])
        elif self.flap_mode is not None:
            beta, rate_scaled = np.split(rotor_state[3:], 2)
        disk_radius = radius[..., 0]
        if self.lag_mode is not None:
            disk_radius = disk_radius * np.cos(beta[:, None])
        induced = self.tip_speed * (
            rotor_state[0] + disk_radius / self.blade.radius_m *
            (rotor_state[1] * np.cos(azimuth) + rotor_state[2] * np.sin(azimuth))[:, None]
        )
        transport = self.omega * radius * tangent[:, None, :]
        points = geom.points_world_m
        if self.flap_mode is not None:
            cosine, sine = np.cos(beta[:, None]), np.sin(beta[:, None])
            span = cosine * radial + sine * normal
            section_normal = cosine * normal - sine * radial
            points = geom.hub_world_m + radius * span[:, None, :]
            rotor_velocity = (
                cosine[:, None, :] * transport
                + self.omega * radius * rate_scaled[:, None, None] * section_normal[:, None, :]
            )
            if self.lag_mode is not None:
                rotor_velocity += lag_rate[:, None, None] * cosine[:, None, :] * transport
            cfd = flow(time_s, points)
            relative = element_relative_velocity_world(
                points, cfd, cg, translation, angular, rotor_velocity, normal, induced
            )
            # Express the section-frame relative velocity in the flat BEM basis.
            sectional = (
                np.sum(relative * tangent[:, None], axis=2, keepdims=True) * tangent[:, None]
                + np.sum(relative * section_normal[:, None], axis=2, keepdims=True) * normal
                + np.sum(relative * span[:, None], axis=2, keepdims=True) * radial[:, None]
            )
            analysis_flow = transport - sectional
            analysis_translation, analysis_angular, analysis_induced = np.zeros(3), np.zeros(3), 0.0
        else:
            analysis_flow = flow(time_s, points)
            analysis_translation, analysis_angular, analysis_induced = translation, angular, induced

        loads = integrate_blade_element_loads(
            self.blade, geom.points_world_m, analysis_flow, self.base.density_kgpm3,
            self.base.radii_m, self.base.widths_m, radial, tangent, normal, geom.hub_world_m,
            cg, analysis_translation, analysis_angular, transport, analysis_induced, azimuth
        )
        element_force = loads.element_force_world_N
        blade_derivative = np.empty(0)
        reaction_moment = np.zeros(3)
        if self.flap_mode is not None:
            flat_normal_load = element_force @ normal
            element_force = element_force + flat_normal_load[..., None] * (section_normal - normal)[:, None]
            mode = self.flap_mode
            flap_moment = np.sum(flat_normal_load * self.base.radii_m[None, :], axis=1)
            gravity = mode.first_mass_moment_kgm * self.base.body_parameters.gravity_mps2
            flap_moment -= gravity * section_normal[:, 2]
            if self.lag_mode is not None:
                tangential_load = np.sum(element_force * tangent[:, None], axis=2)
                lag_moment = cosine[:, 0] * (tangential_load @ self.base.radii_m - gravity * tangent[:, 2])
                blade_derivative, (spring, lag_torque) = coupled_blade_rhs(
                    mode, self.lag_mode, self.omega, beta, rate_scaled, zeta, lag_rate,
                    flap_moment, lag_moment, span @ angular,
                )
                reaction_moment = -spring @ tangent
                lag_reaction = np.sum(lag_torque) * normal
                geom = replace(geom, points_world_m=points, blade_point_velocity_world_mps=(
                    translation + np.cross(angular, points - cg) + rotor_velocity
                ))
            else:
                # Leading-order shaft-rate excitation of a spinning first flap mode.
                flap_moment -= 2.0 * mode.inertia_kgm2 * self.omega * (radial @ angular)
                stiffness_ratio = mode.frequency_per_rev**2 - 1.0
                spring_deflection = beta - mode.precone_rad
                blade_derivative = self.omega * np.concatenate((
                    rate_scaled,
                    flap_moment / (mode.inertia_kgm2 * self.omega**2)
                    - np.sin(beta) * np.cos(beta) - stiffness_ratio * spring_deflection
                ))
                spring = mode.inertia_kgm2 * self.omega**2 * stiffness_ratio
                reaction_moment = -(spring * spring_deflection) @ tangent

        force = np.sum(element_force, axis=(0, 1))
        moment = np.sum(np.cross(points - geom.hub_world_m, element_force), axis=(0, 1))
        thrust = float(force @ normal)
        shaft_moment = float(moment @ normal) * normal if self.lag_mode is None else lag_reaction
        if self.lag_mode is not None:
            arm_moment = np.cross(geom.hub_world_m - cg, force)
            torque = -float(shaft_moment @ normal)
            loads = replace(
                loads, element_force_world_N=element_force, hub_force_world_N=force,
                hub_aerodynamic_moment_world_Nm=moment, hub_axis_moment_world_Nm=shaft_moment,
                cg_moment_force_line_only_world_Nm=arm_moment + shaft_moment,
                cg_moment_rigid_root_bound_world_Nm=arm_moment + moment,
                thrust_N=thrust, shaft_torque_Nm=torque, shaft_power_W=self.omega * torque,
                engine_power_W=self.omega * torque / self.blade.transmission_efficiency,
                diagnostics=replace(loads.diagnostics, negative_shaft_torque=bool(torque < 0),
                                    negative_shaft_power=bool(torque < 0), negative_thrust=thrust < 0),
            )
        external = self.external_disk(flow, time_s, geom, body)
        moment_scale = self.scale * self.blade.radius_m
        forcing = np.array([
            thrust / self.scale,
            -(moment @ geom.e2_world) / moment_scale,
            (moment @ geom.e1_world) / moment_scale,
        ])
        inflow_derivative = self.inflow.rhs(rotor_state[:3], forcing, external, self.tip_speed, self.omega)
        return (
            np.concatenate((inflow_derivative, blade_derivative)), force, moment,
            shaft_moment + reaction_moment, geom, loads, external, induced,
        )

    def trim(self, mean_flow, steps_per_rev=72):
        self.blade = replace(self.blade, cyclic_cos_deg=0.0, cyclic_sin_deg=0.0)
        # Shooting in azimuth, with integrals of force and transmitted CG moment.
        dt = 2.0 * math.pi / (self.omega * steps_per_rev)
        guess = np.zeros(self.state_size + 1)
        guess[0] = math.radians(self.blade.collective_deg)
        guess[1] = self.inflow.lambda_ref

        def cycle(trial):
            self.blade = replace(self.blade, collective_deg=math.degrees(trial[0]))
            state = np.concatenate((trial[1:], np.zeros(10)))

            def derivative(t, augmented):
                rotor_rhs, force, aero_moment, transmitted, geom, _, _, _ = self.evaluate(
                    t, augmented[:self.state_size], self.nominal_body, mean_flow
                )
                arm = geom.hub_world_m - self.base.nominal_cg_world_m
                return np.concatenate((rotor_rhs, force, transmitted + np.cross(arm, force),
                                       aero_moment, [-float(transmitted @ geom.normal_world)]))

            for index in range(steps_per_rev):
                state = rk4_step(derivative, index * dt, state, dt)
            return state[:self.state_size] - trial[1:], state[self.state_size:] / (dt * steps_per_rev)

        def residual(trial):
            periodic, averaged = cycle(trial)
            return np.concatenate(([(averaged[2] - self.weight) / self.weight], periodic))

        solved = root(residual, guess, options={"xtol": 1e-8}, method="hybr")
        periodic, averaged = cycle(solved.x)
        error = max(abs((averaged[2] - self.weight) / self.weight), np.max(np.abs(periodic)))
        if not np.all(np.isfinite(averaged)) or not np.isfinite(error) or error > 1e-7:
            raise RuntimeError("Periodic rotor trim failed: {} (residual {})".format(solved.message, error))
        self.initial_rotor = solved.x[1:].copy()
        self.balance_force = np.array([0.0, 0.0, self.weight]) - averaged[:3]
        self.balance_moment = -averaged[3:6]
        normal = self.geometry(self.nominal_body, 0.0).normal_world
        mean_shaft_torque = float(averaged[9])
        phase_diagnostics = []
        state = self.initial_rotor.copy()
        def rotor_rhs(t, x):
            return self.evaluate(t, x, self.nominal_body, mean_flow)[0]
        for index in range(steps_per_rev):
            time_s = index * dt
            phase_diagnostics.append(self.evaluate(time_s, state, self.nominal_body, mean_flow)[5].diagnostics)
            state = rk4_step(rotor_rhs, time_s, state, dt)
        return {
            "method": "fixed_body_periodic_rotor_shooting",
            "periodic_orbit_shooting": True,
            "phase_samples": steps_per_rev,
            "collective_deg": self.blade.collective_deg,
            "uniform_induced_velocity_mps": self.initial_rotor[0] * self.tip_speed,
            "uniform_total_lambda": float(self.initial_rotor[0]),
            "mean_force_body_N": averaged[:3].tolist(),
            "mean_hub_aero_moment_body_Nm": averaged[6:9].tolist(),
            "mean_thrust_N": float(averaged[:3] @ normal),
            "mean_shaft_torque_Nm": mean_shaft_torque,
            "mean_shaft_power_W": self.omega * mean_shaft_torque,
            "mean_engine_power_W": self.omega * mean_shaft_torque / self.blade.transmission_efficiency,
            "maximum_alpha_domain_violation_count_per_phase": max(d.alpha_domain_violation_count for d in phase_diagnostics),
            "maximum_cl_saturation_count_per_phase": max(d.cl_saturation_count for d in phase_diagnostics),
            "maximum_abs_scaled_residual": float(error),
            "mu_reference": self.inflow.mu,
            "mu_z_reference": self.inflow.mu_z,
            "disk_flow_reference_mps": self.reference_external_disk.tolist(),
            "skew_angle_deg": math.degrees(self.inflow.skew_rad),
            "momentum_reference_lambda": self.inflow.lambda_ref,
            "momentum_reference_induced_mps": self.inflow.lambda_ref * self.tip_speed,
            "still_air_reference_induced_mps": self.base.trim.induced_velocity_mps,
            "initial_rotor_state": self.initial_rotor.tolist(),
            "periodicity_max_abs": float(np.max(np.abs(periodic))),
            "mean_vertical_force_relative_error": float((averaged[2] - self.weight) / self.weight),
            "balance_force_N": self.balance_force.tolist(),
            "balance_moment_Nm": self.balance_moment.tolist(),
            "steps_per_revolution": steps_per_rev,
        }

    def rhs(self, time_s, state, flow, control_force, control_moment):
        body, rotor = state[:6], state[6:]
        rotor_rhs, force, moment, transmitted, _, _, external, _ = self.evaluate(
            time_s, rotor, body, flow
        )
        self.diagnostics.inflow_rhs_calls += 1
        inflow_perturbation = rotor[:3] - np.array([self.inflow.lambda_ref, 0.0, 0.0])
        axial_perturbation = -external[2] / self.tip_speed - self.inflow.mu_z
        self.diagnostics.maximum_abs_delta_inflow_ratio = max(
            self.diagnostics.maximum_abs_delta_inflow_ratio, np.max(np.abs(inflow_perturbation))
        )
        self.diagnostics.maximum_abs_delta_mu_z = max(
            self.diagnostics.maximum_abs_delta_mu_z, abs(axial_perturbation)
        )
        rotation = rotation_body_to_world(body[2], body[3])
        loads = BodyLoads(
            rotor_force_body_N=rotation.T @ force,
            hub_aero_moment_body_Nm=rotation.T @ moment,
            transmitted_hub_moment_body_Nm=rotation.T @ transmitted,
            other_force_body_N=self.balance_force + control_force,
            other_moment_body_Nm=self.balance_moment + control_moment
        )
        body_rhs = rigid_body_3dof_rhs(
            time_s, body, self.base.body_parameters, loads, self.diagnostics
        )
        return np.concatenate((body_rhs, rotor_rhs))

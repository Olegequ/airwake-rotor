# Copyright (c) 2026 Olegequ.
from types import SimpleNamespace

from airwake_rotor.final_output_gate import _current_run_signature
from airwake_rotor.rvmd_nato_coupling_pipeline import _study_run_signature


def test_production_gate_binds_to_current_coupling_inputs(tmp_path):
    context = SimpleNamespace(
        config_path=tmp_path / "study.json", rotor_config_path=tmp_path / "rotors.json",
        dynamic_overrides_path=tmp_path / "overrides.json", output_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache", config={"study":{
            "strouhal_reference_length_m":13.716, "strouhal_reference_velocity_mps":20.0}},
    )
    modal = context.output_dir / "02_rvmd"
    paths=[context.config_path,context.rotor_config_path,context.dynamic_overrides_path,
           context.cache_dir/"metadata.json",context.cache_dir/"manifest.json"]
    paths += [modal / name for name in ["metadata.json","temporal_model.npz",
                                       "mean_field_physical.npy","spatial_modes_physical.npy"]]
    for path in paths:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b"synthetic signature fixture")
    signature=_study_run_signature(context,modal)
    assert _current_run_signature(context)==signature
    assert _study_run_signature(context,modal,"oblique-flap-lag")!=signature
    context.config["study"]["strouhal_reference_length_m"]=19.1
    assert _current_run_signature(context)!=signature
    context.config["study"]["strouhal_reference_length_m"]=13.716
    (context.cache_dir/"metadata.json").write_bytes(b"changed input")
    assert _current_run_signature(context)!=signature

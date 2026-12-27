# Copyright (c) 2026 Olegequ.
"""Verify that displayed evidence is traceable to code, inputs and histories."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/bo105_validation"


def test_nasa_evidence_keeps_calibration_separate_from_prediction():
    points=json.loads((DATA/"reference_points.json").read_text())["cases"]
    frame=pd.read_csv(DATA/"published/performance_comparison.csv")
    assert len(frame)==7*2*7
    for case in points:
        subset=frame[frame["case"]==case["id"]]
        assert set(subset.role)=={case["role"]}
        for metric,value in case["measured"].items():
            np.testing.assert_allclose(subset.loc[subset.metric==metric,"measured"],value,rtol=0,atol=0)
    assert frame.loc[frame.role=="withheld","case"].nunique()==3
    np.testing.assert_allclose(frame.predicted-frame.measured,frame.difference,atol=1e-14)
    imposed=frame[(frame.treatment=="matched_thrust")&(frame.metric=="ct_over_sigma")]
    assert imposed.imposed.all()
    np.testing.assert_allclose(imposed.measured,imposed.predicted,rtol=1e-8)
    audit=json.loads((DATA/"published/performance_audit.json").read_text())
    for name,expected in audit["kernel_sources_normalized_sha256"].items():
        current=((ROOT/"src/airwake_rotor"/name).read_text(encoding="utf-8").rstrip()+"\n").encode()
        assert hashlib.sha256(current).hexdigest()==expected
    config=((ROOT/"config/bo105_low_speed.json").read_text(encoding="utf-8").rstrip()+"\n").encode()
    assert hashlib.sha256(config).hexdigest()==audit["rotor_config_normalized_sha256"]


def test_deck_step_halving_summary_matches_distributed_histories():
    frame=pd.read_csv(DATA/"published/deck_response.csv")
    summary=pd.read_csv(DATA/"published/deck_comparison.csv").set_index("channel")
    cases={name:group for name,group in frame.groupby("case")}
    for group in cases.values():
        np.testing.assert_allclose(group.time_s,1+np.arange(801)*.0125,rtol=0,atol=1e-12)
    for channel,row in summary.iterrows():
        a=cases["flap_only_5deg"][channel].to_numpy()
        b=cases["step_5deg"][channel].to_numpy()
        c=cases["step_2.5deg"][channel].to_numpy()
        np.testing.assert_allclose([a.std(),b.std(),c.std()],row[["flap_std","coupled_std","fine_std"]],rtol=1e-10)
        error=100*np.sqrt(np.mean((c-b)**2))/c.std()
        np.testing.assert_allclose(error,row.step_halving_rms_difference_over_fine_std_pct,rtol=1e-10)

# Copyright (c) 2026 Olegequ.
"""Rebuild GitHub preview figures from the distributed BO-105 evidence CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airwake_rotor.branding import save_figure

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs/assets"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none"}):
        data = pd.read_csv(HERE / "published/performance_comparison.csv")
        fig, axes = plt.subplots(2,2,figsize=(10,8),layout="constrained")
        specs = [("ct_over_sigma","tabulated_controls","Thrust coefficient CT / sigma"),
                 ("cp_over_sigma","matched_thrust","Power coefficient CP / sigma"),
                 ("shaft_hub_roll_moment_over_sigma","matched_thrust","Hub roll moment coefficient / sigma"),
                 ("shaft_hub_pitch_moment_over_sigma","matched_thrust","Hub pitch moment coefficient / sigma")]
        for ax,(metric,treatment,title) in zip(axes.flat,specs):
            subset=data[(data.metric==metric)&(data.treatment==treatment)]
            values=subset[["measured","predicted"]].to_numpy()
            assert len(subset)==7 and np.isfinite(values).all()
            low,high=values.min(),values.max()
            pad=max((high-low)*.16,1e-7)
            low,high=low-pad,high+pad
            ax.plot([low,high],[low,high],color="0.6",ls="--",lw=1,label="Agreement")
            for role,color,marker,label in [("calibration","#B66B25","o","Calibration (4)"),
                                            ("withheld","#176B9D","s","Withheld (3)")]:
                s=subset[subset.role==role]
                ax.scatter(s.measured,s.predicted,color=color,marker=marker,s=40,label=label,zorder=3)
            ax.set(xlim=(low,high),ylim=(low,high),xlabel="NASA measured",ylabel="Model predicted",
                   title=title)
            ax.set_aspect("equal",adjustable="box")
            ax.ticklabel_format(axis="both",style="sci",scilimits=(-2,2))
            ax.grid(alpha=.18)
        axes[0,0].legend(fontsize=8,loc="upper left")
        fig.suptitle("BO-105 low-speed rotor benchmark | NASA TM-110356",fontsize=14)
        for ext in ["png","svg"]:
            save_figure(fig,OUT/f"bo105_performance.{ext}",dpi=180)
        plt.close(fig)

        responses=pd.read_csv(HERE / "published/deck_response.csv")
        fig, axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout="constrained")
        for ax,channel,label in zip(axes,["roll_deg","pitch_deg","heave_m"],["Roll (deg)","Pitch (deg)","Heave (m)"]):
            for case,color,style,legend in [("flap_only_5deg","#B66B25","-","Flap only, 5 deg"),
                ("step_5deg","#176B9D","--","Flap + lag, 5 deg"),
                ("step_2.5deg","#27845E",":","Flap + lag, 2.5 deg")]:
                s=responses[responses["case"]==case]
                assert len(s)==801 and np.all(np.diff(s.time_s)>0)
                ax.plot(s.time_s,s[channel],color=color,ls=style,lw=1.5,label=legend)
            ax.set_ylabel(label); ax.grid(alpha=.18)
        axes[0].legend(ncol=3,fontsize=9)
        axes[-1].set(xlabel="Time (s)",xlim=(1,11))
        fig.suptitle("BO-105 deck response | archived model and step-size comparison",fontsize=14)
        for ext in ["png","svg"]:
            save_figure(fig,OUT/f"bo105_deck_response.{ext}",dpi=180)
        plt.close(fig)

    for name in ["bo105_performance.svg", "bo105_deck_response.svg"]:
        path = OUT / name
        path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

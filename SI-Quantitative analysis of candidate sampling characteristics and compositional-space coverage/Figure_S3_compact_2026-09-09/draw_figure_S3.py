"""Render Figure S3 with compact row spacing and native high-resolution export."""
from pathlib import Path
import json
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))

import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist, pdist
from scipy.stats import mannwhitneyu
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
from audit_panel_alignment import require_matplotlib_panel_alignment

ELEMENTS = ["Au", "Cu", "Pd", "Pt", "Ir"]
STRATEGIES = {
    "GA": dict(key="theo-gen", label="TEA & GA", color="#2a78d6"),
    "GLOSS": dict(key="theo-tra", label="TEA & GLOSS", color="#eb6834"),
}
RAMP = {
    "GA": ["#9ec5f4", "#6da7ec", "#3987e5", "#184f95"],
    "GLOSS": ["#f7c0aa", "#f29a78", "#ee7d50", "#b8461e"],
}
RADII = np.linspace(0, .30, 61)
N_REFERENCE = 20000
FIGURE_SIZE = (7.0866, 5.42)
ROW_SPACING = .22
TIFF_DPI = 1800


def load_data():
    data = {}
    for strategy, cfg in STRATEGIES.items():
        batches = []
        for number in range(1, 5):
            df = pd.read_csv(HERE / "data" / f"recommend_perf_highway_nn-{cfg['key']}_{number}.csv")
            for element in ELEMENTS:
                df[element] = df[element].astype(str).str.removesuffix("ml").astype(float)
            x = df[ELEMENTS].values.astype(float)
            assert x.shape == (40, 5) and np.isfinite(x).all() and (x > 0).all()
            batches.append(x / x.sum(axis=1, keepdims=True))
        data[strategy] = batches
    return data


def sample_reference():
    # Computational reference compositions have no assigned experimental outcomes.
    rng = np.random.RandomState(42)
    output = []
    while len(output) < N_REFERENCE:
        block = rng.dirichlet(np.ones(5), size=N_REFERENCE * 4)
        output.extend(block[((block >= .05) & (block <= .35)).all(axis=1)].tolist())
    return np.array(output[:N_REFERENCE])


def calculate(data):
    reference = sample_reference()
    novelty, pairwise, coverage = {}, {}, {}
    source = HERE / "source_data"
    source.mkdir(exist_ok=True)
    arows, brows, crows, drows, tests = [], [], [], [], []
    for strategy, batches in data.items():
        novelty[strategy], pairwise[strategy], coverage[strategy] = [], [], []
        for stage, current in enumerate(batches):
            if stage < 3:
                for point, x in enumerate(current, 1):
                    arows.append(dict(strategy=strategy, source_file_batch=stage+1,
                                      point=point, **dict(zip(ELEMENTS, x))))
            distances = pdist(current)
            pairwise[strategy].append(distances)
            for distance in distances:
                crows.append(dict(strategy=strategy, recommendation_stage=stage,
                                  source_file_batch=stage+1, pairwise_distance=distance))
            if stage:
                prior = np.vstack(batches[:stage])
                distance = cdist(current, prior).min(axis=1)
                novelty[strategy].append(distance)
                for point, value in enumerate(distance, 1):
                    brows.append(dict(strategy=strategy, recommendation_stage=stage,
                        source_file_batch=stage+1, prior_experimental_count=40*stage,
                        point=point, min_distance_to_prior=value))
            cumulative_recommendations = np.vstack(batches[:stage+1])
            dmin = cdist(reference, cumulative_recommendations).min(axis=1)
            fractions = np.array([(dmin <= r).mean() for r in RADII])
            assert np.all(np.diff(fractions) >= 0)
            coverage[strategy].append(fractions)
            for radius, fraction in zip(RADII, fractions):
                drows.append(dict(strategy=strategy, recommendation_stage=stage,
                    experimental_training_budget=40*stage,
                    cumulative_recommended_count=40*(stage+1),
                    radius=radius, fraction=fraction))
    for stage in range(1, 4):
        result = mannwhitneyu(novelty["GLOSS"][stage-1], novelty["GA"][stage-1],
                              alternative="greater", method="asymptotic", use_continuity=True)
        tests.append(dict(recommendation_stage=stage, n_GA=40, n_GLOSS=40,
                          U=result.statistic, p=result.pvalue))
    for name, rows in [("S3a_compositions", arows), ("S3b_novelty_distance", brows),
                       ("S3c_pairwise_distance", crows), ("S3d_coverage_curve", drows),
                       ("S3b_statistics", tests)]:
        pd.DataFrame(rows).to_csv(source / f"{name}.csv", index=False, encoding="utf-8-sig")
    assert len(arows) == 240 and len(brows) == 240 and len(crows) == 6240
    return novelty, pairwise, coverage, tests


def configure_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": .6,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def letter(ax, value):
    ax.text(0, 1, value, transform=ax.transAxes + ScaledTranslation(-18/72, 6/72, ax.figure.dpi_scale_trans),
            ha="left", va="bottom", fontweight="bold", fontsize=12)


def boxes(ax, series, stages, ylabel, points):
    for strategy in STRATEGIES:
        offset = -.19 if strategy == "GA" else .19
        color = STRATEGIES[strategy]["color"]
        positions = np.arange(len(stages)) + offset
        ax.boxplot(series[strategy], positions=positions, widths=.32, patch_artist=True,
            showfliers=not points, whis=(5,95),
            medianprops=dict(color="white", lw=1),
            boxprops=dict(facecolor=color, edgecolor="none", alpha=.85),
            whiskerprops=dict(color=color, lw=.7), capprops=dict(color=color, lw=.7),
            flierprops=dict(marker="o", markersize=1.2, markerfacecolor=color, markeredgecolor="none", alpha=.5))
        if points:
            # Fixed visual jitter only; every measured composition is retained.
            rng = np.random.RandomState(0)
            for pos, values in zip(positions, series[strategy]):
                ax.scatter(pos+rng.uniform(-.09,.09,len(values)), values, s=4, color="white",
                           edgecolor=color, linewidths=.4, zorder=3, alpha=.9)
        else:
            ax.scatter(positions, [np.mean(v) for v in series[strategy]], marker="D", s=7,
                       color="white", edgecolor="black", linewidths=.5, zorder=4)
    ax.set_xticks(range(len(stages)), [f"Batch {s}" for s in stages])
    ax.set_xlim(-.6, len(stages)-.4)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, None)


def render(data, novelty, pairwise, coverage, tests):
    configure_style()
    fig = plt.figure(figsize=FIGURE_SIZE)
    # Preserve the original physical margins and panel sizes while reducing the row gap.
    gs = fig.add_gridspec(2,2,left=.09,right=.98,
        top=1-(5.9055*.075)/FIGURE_SIZE[1],
        bottom=(5.9055*.085)/FIGURE_SIZE[1],hspace=ROW_SPACING,wspace=.30)
    ags = gs[0,0].subgridspec(1,2,wspace=.12)
    aa = [fig.add_subplot(ags[0,i]) for i in range(2)]
    b, c, d = fig.add_subplot(gs[0,1]), fig.add_subplot(gs[1,0]), fig.add_subplot(gs[1,1])
    for ax, strategy in zip(aa, STRATEGIES):
        selected = np.vstack(data[strategy][:3])
        assert len(selected) == 120
        for x in selected:
            ax.plot(range(5), x, color=STRATEGIES[strategy]["color"], lw=.5, alpha=.25, solid_capstyle="round")
        for y in [.05,.35]:ax.axhline(y, color="#9a9a9a", lw=.5, ls=(0,(2,2)))
        ax.set_xticks(range(5), ELEMENTS)
        ax.set_xlim(-.3,4.3); ax.set_ylim(0,.4)
        ax.set_title(f"{STRATEGIES[strategy]['label']}  (n = {len(selected)})", pad=5)
    aa[0].set_ylabel("Atomic fraction")
    aa[1].tick_params(labelleft=False)
    boxes(b,novelty,[1,2,3],"Min. distance to previously\ntested compositions",True)
    max_novelty=max(v.max() for vs in novelty.values() for v in vs)
    b.set_ylim(0,max_novelty*1.15)
    for pos,test in enumerate(tests):
        mantissa, exponent = f"{test['p']:.2e}".split("e")
        notation = rf"$P = {mantissa} \times 10^{{{int(exponent)}}}$"
        b.text(pos,max_novelty*1.095,notation,ha="center",va="center",fontsize=7.2,color="#454545")
    boxes(c,pairwise,[0,1,2,3],"Within-batch pairwise\ncompositional distance",False)
    for strategy in STRATEGIES:
        for stage, values in enumerate(coverage[strategy]):
            d.plot(RADII,values,color=RAMP[strategy][stage],lw=1.6 if stage==3 else .9,solid_capstyle="round")
    d.set_xlim(0,.3); d.set_ylim(0,1)
    d.set_xlabel("Neighbourhood radius r (Euclidean, atomic fraction)")
    d.set_ylabel("Fraction of feasible\ncomposition space covered")
    d.set_yticks([0,.25,.5,.75,1])
    handles=[]
    for strategy in STRATEGIES:
        handles.append(Line2D([],[],color="none",label=STRATEGIES[strategy]["label"]))
        for stage in range(4):
            handles.append(Line2D([],[],color=RAMP[strategy][stage],lw=1.6 if stage==3 else .9,label=str(40*stage)))
    legend=d.legend(handles=handles,loc="upper left",bbox_to_anchor=(.010,.985),ncol=2,
        columnspacing=.45,title="Experimental training budget\n(compositions)",title_fontsize=6.5,
        handlelength=.9,handletextpad=.25,borderaxespad=.2,labelspacing=.30)
    legend._legend_box.align="center"
    legend.get_title().set_multialignment("center")
    strategy_handles=[Patch(facecolor=cfg["color"],label=cfg["label"]) for cfg in STRATEGIES.values()]
    b.legend(handles=strategy_handles,loc="lower right",bbox_to_anchor=(1,1.018),ncol=2,
             handlelength=1,borderaxespad=0,columnspacing=1)
    c.legend(handles=strategy_handles+[Line2D([],[],marker="D",ls="none",markersize=2.6,
        markerfacecolor="white",markeredgecolor="black",markeredgewidth=.5,label="Mean")],
        loc="lower right",bbox_to_anchor=(1,1.018),ncol=3,handlelength=1,borderaxespad=0,columnspacing=1)
    for ax, lab in [(aa[0],"a"),(b,"b"),(c,"c"),(d,"d")]:letter(ax,lab)
    for ax in [*aa,b,c,d]:
        for spine in ax.spines.values():spine.set_visible(True)
        ax.tick_params(axis="both",which="both",direction="in",top=False,right=False)
        assert all(not tick.tick2line.get_visible() for tick in ax.xaxis.get_major_ticks())
        assert all(not tick.tick2line.get_visible() for tick in ax.yaxis.get_major_ticks())
    fig.canvas.draw()
    qa=HERE/"qa";qa.mkdir(exist_ok=True)
    assert abs(aa[0].get_position().x0-c.get_position().x0)<1e-10
    assert abs(aa[1].get_position().x1-c.get_position().x1)<1e-10
    require_matplotlib_panel_alignment(fig,json_out=qa/"Figure_S3.alignment.json",
        overlay_svg=qa/"Figure_S3.alignment.svg",axes=[*aa,b,c,d],panel_ids=["a","a_right","b","c","d"],
        row_groups=[["a","a_right"],["a","b"],["c","d"]],column_groups=[["b","d"]],
        exemptions=[dict(panels=["a_right"],checks=["panel-label"],
                         reason="Second strategy axis inside panel a shares its panel letter.")],
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=False,strict=True)
    # Panel a has two axes and one shared letter; check all four letters separately.
    require_matplotlib_panel_alignment(fig,json_out=qa/"Figure_S3.panel_letters.json",
        axes=[aa[0],b,c,d],panel_ids=["a","b","c","d"],
        row_groups=[["a","b"],["c","d"]],column_groups=[["b","d"]],
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    fig.savefig(HERE/"Figure_S3.pdf")
    fig.savefig(HERE/"Figure_S3.svg")
    fig.savefig(HERE/"Figure_S3.png",dpi=1200)
    fig.savefig(HERE/"Figure_S3_preview.png",dpi=300)
    fig.savefig(HERE/"Figure_S3.tiff",dpi=TIFF_DPI,pil_kwargs={"compression":"tiff_lzw"})
    legend_box=legend.get_window_extent(fig.canvas.get_renderer()).transformed(d.transAxes.inverted())
    (qa/"render_contract.json").write_text(json.dumps(dict(
        panel_a_counts={s:120 for s in data},panel_a_file_batches=[1,2,3],
        panel_b_display_stages=[1,2,3],panel_b_file_batches=[2,3,4],
        panel_c_display_stages=[0,1,2,3],panel_c_file_batches=[1,2,3,4],
        panel_d_training_budgets=[0,40,80,120],panel_d_recommended_counts=[40,80,120,160],
        panel_label_pt=12,spines="all four",ticks="inward on bottom and left only",raster_dpi=TIFF_DPI,
        png_dpi=1200,figure_size_inches=FIGURE_SIZE,
        row_gap_mm=(b.get_position().y0-d.get_position().y1)*FIGURE_SIZE[1]*25.4,
        original_row_gap_mm=5.9055*.84/2.46*.46*25.4,
        panel_height_mm=b.get_position().height*FIGURE_SIZE[1]*25.4,
        coverage_reference_points=N_REFERENCE,reference_seed=42,
        legend_axes_bbox=list(legend_box.bounds),scipy_version=scipy.__version__,
        p_value_display="Asymptotic P values in scientific notation; no inequality rounding"),indent=2),encoding="utf-8")
    plt.close(fig)


def main():
    data=load_data()
    novelty,pairwise,coverage,tests=calculate(data)
    render(data,novelty,pairwise,coverage,tests)
    print(json.dumps(tests,indent=2))
    print("Exported Figure S3 and source data")


if __name__=="__main__":main()

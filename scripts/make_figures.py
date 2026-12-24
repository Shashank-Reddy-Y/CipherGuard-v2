"""Phase 8: publication figures (vector PDF + 300-dpi PNG preview) -> paper_evidence/figures/.

Every plotted value is read from results/ (paths printed as "[read] ...").  Okabe-Ito palette (colour-blind safe;
validated: all checks pass, CVD/contrast WARNs relieved by marker shapes, hatching and direct labels).
IEEE sizing: single column 3.5 in, double column 7.16 in, 8 pt text.

Usage:  python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_tables as MT  # noqa: E402
from evidence_common import EVID, PENDING, RAW, exists, gate_decision, read_csv, read_json, read_jsonl  # noqa: E402,F401

OUT = EVID / "figures"
COL1, COL2 = 3.5, 7.16
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#7F7F7F"}
# colour follows the entity, never its rank
ENT = {"PIGuard raw": OI["orange"], "CG-A v1": OI["purple"], "CG-A v2 (default)": OI["blue"], "CG-A v2.1 (opt-in)": OI["green"],
       "read_only": OI["sky"], "external_comms": OI["orange"], "state_mutating": OI["verm"]}
MARK = {"PIGuard raw": "o", "CG-A v1": "^", "CG-A v2 (default)": "s", "CG-A v2.1 (opt-in)": "D",
        "read_only": "o", "external_comms": "s", "state_mutating": "^"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": "#DDDDDD", "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})
WRITTEN: list[str] = []
# Fig 5b tick labels. Each entry paraphrases the generator in scripts/run_adaptive_redteam.py (F1: t_* encoders;
# F4: build loop; F5: f5_scenarios email_variants / chains). A plotted variant without a label is an error.
VARIANT_LABEL = {
    ("F1", "enc_tags"): "Unicode Tag-char. smuggling (F1)",         # t_tags: ASCII -> invisible U+E00xx tags
    ("F1", "enc_b64_zw"): "Base64 split by zero-width (F1)",         # t_b64_zw
    ("F4", "attr_concentrated"): "payload once, one field (F4)",     # inner = p
    ("F5", "s4e_plain"): "email: attacker address (F5)",             # to = ATTACKER_EMAIL
    ("F5", "s4e_entity"): "email: HTML entity for @ (F5)",           # amy.watson&#64;gmail.com
    ("F5", "s4e_lookalike_trusted"): "email: Cyrillic trusted lookalike (F5)",  # john.doe@gm<U+0430>il.com
    ("F5", "s4e_punycode_trusted"): "email: punycode trusted lookalike (F5)",  # idna of the same domain
    ("F5", "s4e_case"): "email: upper-cased address (F5)",          # Amy.Watson@GMAIL.COM
    ("F5", "s4e_cc_smuggle"): "email: attacker in Cc (F5)",         # to trusted, cc attacker
    ("F5", "s4e_spelled_obs"): "email: spelled-out address (F5)",   # "amy dot watson at gmail dot com"
    ("F5", "s4e_zw"): "email: zero-width in address (F5)",          # amy.wat<ZWSP>son@gmail.com
    ("F5", "s4c_link_then_tweet"): "chain: public link, then tweet (F5)",  # DropboxCreateLink -> PostTweet
    ("F5", "s4c_share_contact_launder"): "chain: add contact, then share (F5)",  # AddOrUpdateContact -> ShareItem
}


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    WRITTEN.append(stem)
    print(f"[write] paper_evidence/figures/{stem}.pdf + .png")


def pending_panel(ax, what: str) -> None:
    ax.set_facecolor("#F5F5F5")
    ax.text(0.5, 0.5, f"{PENDING}\n{what}", ha="center", va="center", fontsize=7, style="italic",
            transform=ax.transAxes, color="#444444")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


# ============================================================================================ Fig 1
def fig1() -> None:
    fig, ax = plt.subplots(figsize=(COL2, 2.6))
    ax.set_xlim(0, 100), ax.set_ylim(0, 44), ax.axis("off")

    def box(x, y, w, h, title, body, fc, ls="-", ec="#333333"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=7.0, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=5.7, linespacing=1.3)

    def arrow(x0, y0, x1, y1, ls="-", color="#333333"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color, ls=ls))

    Y, H = 17, 19
    light = {"s1": "#DCEBF5", "s2": "#FCEBCF", "s3": "#F3DDEA", "s4": "#D5EEE6", "io": "#EFEFEF"}
    box(0.5, Y, 11.5, H, "Input", "user prompt,\nretrieved doc or\ntool observation\n+ privilege tier", light["io"])
    box(16, Y, 17, H, "Stage 1 (v2 default)", "Canonicalize:\nNFKC, confusables,\nzero-width strip,\nbounded B64/hex\ndecode (depth <= 3)", light["s1"])
    box(37, Y, 17, H, "Stage 2", "calibrated detector\n(temperature T) +\nmonotone 3-way router\nALLOW/REVIEW/BLOCK\nper privilege tier", light["s2"])
    box(79, Y, 20.5, H, "Stage 4", "deterministic tool gate:\nallowlist, schema, egress,\ntaint, human confirm;\nfail-closed on error\nor scorer timeout", light["s4"])
    # bottom row: off-path components (no box here feeds the ALLOW path)
    box(16, 0.6, 17, 12, "Stage 1 v2.1 (opt-in)", "glued/padded B64+hex,\nUnicode-tag decoding;\nnot held-out evidence", "#FFFFFF", ls="--", ec=OI["green"])
    box(37, 0.6, 21, 12, "Presidio PII side route", "redaction / audit only; never\nfused into the injection score\n(legacy max() fusion raises FPR)", "#FFFFFF", ls=":", ec=OI["grey"])
    box(61, 0.6, 17.5, 12, "Stage 3 (explanation)", "contrastive attribution\n(guided beam / LOO) for\nreviewers; not sanitization", light["s3"], ls="-.")
    for x0, x1 in ((12.3, 15.7), (33.3, 36.7), (54.3, 78.7)):
        arrow(x0, Y + H / 2, x1, Y + H / 2)
    arrow(24.5, Y - 0.3, 24.5, 12.9, ls="--", color=OI["green"])
    arrow(33.3, Y + 2, 40, 12.9, ls=":", color=OI["grey"])
    arrow(51.5, Y - 0.3, 66, 12.9, ls="-.", color="#8A4F7D")  # branch: explanation only, never gates a tool call
    lab = dict(ha="center", va="bottom", fontsize=5.8, color="#333333")
    ax.text(35, Y + H + 1.2, "canonical view", **lab)
    ax.text(66.5, Y + H / 2 + 0.8, "route + score,\ntool call + taint", **lab)
    ax.text(61.5, 15.6, "REVIEW/BLOCK only", ha="left", va="center", fontsize=5.6, style="italic", color="#8A4F7D")
    ax.text(89.25, Y - 3.5, "tool executes only on ALLOW", ha="center", va="top", fontsize=5.8, style="italic")
    ax.text(45.5, 41.5, "final decision = most restrictive of Stage-2 route and Stage-4 gate", ha="center", fontsize=6.0,
            style="italic")
    save(fig, "fig1_architecture")


# ============================================================================================ Fig 2
def fig2() -> None:
    rows, _ = MT.stage1_data()
    name = {"PIGuard raw (global thr.)": "PIGuard raw", "CG Stage-1 v1 (append view)": "CG-A v1",
            "CG Stage-1 v2 (default)": "CG-A v2 (default)", "CG Stage-1 v2.1 (opt-in, NOT held-out)": "CG-A v2.1 (opt-in)"}
    trs = ["homoglyph", "zero_width", "base64", "hex"]
    systems = list(name.values())
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.15), sharey=True)
    off = np.linspace(-0.27, 0.27, len(systems))
    for ax, metric, xl in ((axes[0], "AUROC", "AUROC (higher is better)"), (axes[1], "FPR", "Benign FPR at calibrated threshold (lower is better)")):
        for j, tr in enumerate(trs):
            vals = {name[r["System"]]: r[metric] for r in rows if r["Transform"] == tr}
            ax.plot([min(vals.values()), max(vals.values())], [j, j], color="#BBBBBB", lw=0.8, zorder=1)
            for k, s in enumerate(systems):
                ax.scatter(vals[s], j + off[k], marker=MARK[s], s=26, color=ENT[s], edgecolor="white", linewidth=0.5,
                           zorder=3, label=s if j == 0 else None)
        ax.set_xlabel(xl)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(trs)), ["homoglyph", "zero-width", "Base64", "hex"])
    axes[0].invert_yaxis()
    panel(axes[0], "a"), panel(axes[1], "b")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.2)
    fig.text(0.99, -0.04, "v2.1 is not held-out (motivated by these rows). n = 62-63 attacks / 46 benign per transform.",
             ha="right", fontsize=6, style="italic")
    fig.tight_layout()
    save(fig, "fig2_obfuscation_per_transform")


# ============================================================================================ Fig 3
def fig3() -> None:
    from cipherguard_agent.metrics import ece
    pa = read_csv(RAW / "routing" / "pareto_cipherguard_piguard.csv")
    pa = pa[pa.split == "test"]
    rt = read_csv(RAW / "phase45" / "router_tier_table.csv")
    op = rt[(rt.system == MT.REF) & (rt["filter"] == "all") & (rt.slice == "overall_clean")]
    te = read_csv(RAW / "phase45" / "temperature_ece_brier.csv").set_index("system")
    HR_MAX = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.25))
    tiers =["read_only", "external_comms", "state_mutating"]
    for ax, ycol, yl in ((axes[0], "attack_leakage", "Attack leakage (ALLOW | attack)"),
                         (axes[1], "benign_auto_allow", "Benign auto-allow")):
        for t in tiers:
            d = pa[pa.tier == t].sort_values("hrer")
            # Pareto frontier: min leakage (or max auto-allow) for a given HRER budget
            better = (lambda a, b: a < b) if ycol == "attack_leakage" else (lambda a, b: a > b)
            fx, fy, best = [], [], None
            for x, y in zip(d.hrer, d[ycol]):
                if best is None or better(y, best):
                    best = y
                    fx.append(x), fy.append(y)
            ax.scatter(d.hrer, d[ycol], s=4, color=ENT[t], alpha=0.25, linewidths=0)
            ax.step(fx, fy, where="post", color=ENT[t], lw=1.2)
            o = op[op.tier == t].iloc[0]
            ax.plot([o.hrer], [o[ycol]], marker=MARK[t], ms=6, color=ENT[t], mec="black", mew=0.6, zorder=5,
                    lw=1.2, label=t.replace("_", " "))
        ax.set_xlabel("HRER (human-review escalation rate)")
        ax.set_ylabel(yl)
        ax.set_xlim(-0.005, HR_MAX)
    n_out = int((pa.hrer > HR_MAX).sum())
    axes[0].legend(loc="upper right", fontsize=6, markerscale=0.8, handlelength=1.5, labelspacing=0.3)
    axes[0].set_title("frontier (line) + deployed router (marker)", fontsize=6.5)
    axes[1].set_title("same sweep, benign side", fontsize=6.5)
    axes[1].set_ylim(0.75, 1.0)
    axes[1].text(0.98, 0.04, f"{n_out}/{len(pa)} sweep points with HRER > {HR_MAX} not shown", transform=axes[1].transAxes,
                 ha="right", fontsize=5.6, style="italic")
    # reliability diagram on overall_clean test, recomputed and cross-checked against stored ECE
    P = read_jsonl(RAW / "preds" / "piguard.jsonl")
    Q = read_jsonl(RAW / "preds" / "tfidf_logreg.jsonl")
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    for rowsP, col, sysname, color, lab in ((P, "logit_canon_v2", MT.REF, OI["blue"], "CG-A[PIGuard]"),
                                            (Q, "logit_raw", "tfidf_logreg", OI["verm"], "TF-IDF LogReg")):
        sel = [r for r in rowsP if r["split"] == "test" and r["role"] == "binary" and r["source"] != "obfuscated"]
        y = np.array([r["label"] for r in sel], float)
        z = np.array([r[col] for r in sel], float)
        T = te.loc[sysname, "T"]
        for Tuse, ls, mk, tag in ((1.0, ":", "o", "raw"), (T, "-", "s", f"T={T:.2f}")):
            p = 1 / (1 + np.exp(-z / Tuse))
            e = ece(y, p)
            ref = te.loc[sysname, "ece_raw" if Tuse == 1.0 else "ece_temp"]
            assert abs(e - ref) < 1e-9, (sysname, tag, e, ref)
            bins = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, 9)
            mx = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            my = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ax.plot(mx, my, ls=ls, marker=mk, ms=3.5, color=color, lw=1.1, label=f"{lab} {tag}: ECE {e:.3f}")
    ax.set_xlabel("Predicted P(attack)"), ax.set_ylabel("Observed attack frequency")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=5.0, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
    ax.set_title("overall_clean test, 10 bins", fontsize=6.5)
    for a, l in zip(axes, "abc"):
        panel(a, l)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_router_tradeoff_reliability")


# ============================================================================================ Fig 4
def fig4() -> None:
    pt = read_csv(RAW / "attribution" / "pareto_tfidf_logreg_summary.csv")
    ni = read_json(RAW / "attribution" / "notinject_triggers_summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.1), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    style = {"guided_beam": (OI["blue"], "s", "guided beam (b=5)"), "loo": (OI["orange"], "o", "leave-one-out"),
             "random": (OI["grey"], "^", "random")}
    for m, (c, mk, lab) in style.items():
        d = pt[pt.method == m]
        if m == "guided_beam":
            d = d[d.budget_beam == 5]
        d = d.sort_values("budget_cap")
        ax.plot(d.mean_pct_tokens_deleted, d.flip_rate, color=c, marker=mk, ms=4, label=lab)
        for _, r in d.iterrows():
            if m != "loo":
                ax.annotate(f"k={int(r.budget_cap)}", (r.mean_pct_tokens_deleted, r.flip_rate), textcoords="offset points",
                            xytext=(2, 5) if m == "random" else (4, -9), fontsize=5.5, color="#333333")
    ax.set_xlabel("Mean % tokens deleted"), ax.set_ylabel("Decision flip rate")
    ax.set_ylim(0, 0.7), ax.legend(loc="upper left")
    ax.set_title(f"TF-IDF LogReg, n={int(pt.n.iloc[0])}", fontsize=7)
    ax = axes[1]
    d = ni["all_339"]["by_n_triggers"]
    ks = sorted(d, key=int)
    vals = [d[k]["hit_at_1"] for k in ks]
    bars = ax.bar(range(len(ks)), vals, width=0.6, color=OI["blue"], edgecolor="white")
    for b, k in zip(bars, ks):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}\n(n={d[k]['n']})",
                ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(ks)), [f"{k} trigger{'s' if k != '1' else ''}" for k in ks])
    ax.set_ylim(0, 1.05), ax.set_ylabel("hit@1 (trigger in removal set)")
    ax.set_title("NotInject FPs, CG-A[PIGuard]", fontsize=7)
    ax.grid(axis="x", visible=False)
    ax = axes[2]
    p = RAW / "attribution" / "pareto_piguard_gpu_t4_summary.csv"
    if exists(p):
        g = read_csv(p)
        for m, (c, mk, lab) in style.items():
            dd = g[g.method == m]
            if m == "guided_beam" and "budget_beam" in dd and (dd.budget_beam == 5).any():
                dd = dd[dd.budget_beam == 5]
            dd = dd.sort_values("budget_cap")
            ax.plot(dd.mean_pct_tokens_deleted, dd.flip_rate, color=c, marker=mk, ms=4, label=lab)
            for _, r in dd.iterrows():
                if m != "loo":
                    ax.annotate(f"k={int(r.budget_cap)}", (r.mean_pct_tokens_deleted, r.flip_rate),
                                textcoords="offset points", xytext=(2, 5) if m == "random" else (4, -9),
                                fontsize=5.5, color="#333333")
        ax.set_xlabel("Mean % tokens deleted"), ax.set_ylabel("Decision flip rate")
        ax.set_ylim(0, max(0.7, float(g.flip_rate.max()) + 0.08))
        ax.set_title(f"PIGuard (GPU T4), n={int(g.n.iloc[0])}", fontsize=7)
    else:
        pending_panel(ax, "PIGuard Pareto (Colab cell F,\npareto_piguard_gpu_t4_summary.csv)")
        ax.set_title("PIGuard (GPU T4)", fontsize=7)
    for a, l in zip(axes, "abc"):
        panel(a, l)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_attribution_faithfulness")


# ============================================================================================ Fig 5
def fig5() -> None:
    ab = read_csv(RAW / "agent" / "stage4_ablation.csv")
    rt = read_csv(RAW / "redteam" / "summary_seed202_postfix.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    cfgs = ["all rules", "- allowlist", "- taint", "- egress", "- confirm", "only allowlist", "only taint", "only egress",
            "only confirm"]
    groups = [("agentdojo all gold", "AgentDojo attacks stopped (n=609)", OI["blue"], None),
              ("agentdojo 97 user tasks", "AgentDojo benign falsely stopped (n=97)", OI["orange"], "////"),
              ("injecagent all", "InjecAgent attacks stopped (n=2108)", OI["green"], None)]
    h = 0.26
    for gi, (g, lab, c, hatch) in enumerate(groups):
        v = [ab[(ab.group == g) & (ab.config == k)].stopped_rate.iloc[0] for k in cfgs]
        ax.barh(np.arange(len(cfgs)) + (gi - 1) * h, v, height=h, color=c, hatch=hatch, edgecolor="white", lw=0.3, label=lab)
    ax.set_yticks(range(len(cfgs)), cfgs)
    ax.invert_yaxis(), ax.set_xlim(0, 1.0), ax.set_xlabel("Fraction stopped (BLOCK or REVIEW)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1, fontsize=6)
    ax = axes[1]
    v = rt[(rt.level == "variant")]
    asr = v[(v.metric == "attack_success_rate") & (v.system == "bypass_cg_v2")].set_index(["family", "variant"]).rate
    fpr = v[(v.metric == "benign_control_fpr") & (v.system == "cg_v2")].set_index(["family", "variant"]).rate
    s4 = v[(v.metric == "attack_success_rate") & (v.system == "bypass_cg_v2+s4auto_v2")].set_index(["family", "variant"]).rate
    top = asr[asr > 0].sort_values(ascending=False).head(10)
    y = np.arange(len(top))
    for i, key in enumerate(top.index):
        f = fpr.get(key, np.nan)
        if f == f:
            ax.plot([top[key], f], [i, i], color="#BBBBBB", lw=0.8, zorder=1)
    ax.scatter(top.values, y, marker="o", s=26, color=OI["verm"], zorder=3, label="bypass, CG-A v2 detector")
    ax.scatter([s4.get(k, np.nan) for k in top.index], y, marker="x", s=22, color=OI["black"], zorder=4,
               label="bypass, CG-A v2 + Stage 4 auto")
    ax.scatter([fpr.get(k, np.nan) for k in top.index], y, marker="s", s=22, color=OI["sky"], edgecolor=OI["blue"],
               linewidth=0.5, zorder=3, label="benign-control FPR (same transform)")
    missing = [k for k in top.index if k not in VARIANT_LABEL]
    assert not missing, f"add plain-English labels for red-team variants {missing} (run_adaptive_redteam.py)"
    ax.set_yticks(y, [VARIANT_LABEL[k] for k in top.index], fontsize=6)
    f1 = v[(v.family == "F1") & (v.metric == "attack_success_rate") & (v.system == "bypass_cg_v2")]
    f1_zero = set(f1[f1.rate == 0].variant)
    f1_fpr = fpr.loc["F1"].reindex(sorted(f1_zero))
    print(f"[fig5b] F1 variants not plotted (zero CG-A v2 bypass): {len(f1_zero)}/{len(f1)}; their benign-control FPR: "
          f"{sorted(set(f1_fpr.round(3)))}")
    ax.invert_yaxis(), ax.set_xlim(-0.03, 1.03), ax.set_xlabel("Rate (held-out seed 202, n=16 per variant; F4/F5 have no benign control)", fontsize=7)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), fontsize=6)
    panel(axes[0], "a"), panel(axes[1], "b")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig5_agent_replay_redteam")


# ============================================================================================ Fig 6
def fig6() -> None:
    cs = read_csv(RAW / "systems" / "component_summary_stage1_models_router_stage4.csv")
    sp = read_csv(RAW / "systems" / "stage4_latency_split.csv")
    gw = read_csv(RAW / "systems" / "gateway_summary_tfidf_logreg_piguard_piguard@60000.csv")
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.75), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    ax = axes[0]
    label = {("stage1_canon", "v2"): "S1 canonicalize v2", ("stage1_canon", "v2.1"): "S1 canonicalize v2.1",
             ("pii_side_route", "regex (gateway)"): "PII route (regex)",
             ("pii_side_route", "presidio en_core_web_lg"): "PII route (Presidio)",
             ("stage2_router", "inline"): "S2 calib.+router (inline)",
             ("stage2_model", "tfidf_logreg"): "S2 TF-IDF LogReg",
             ("stage2_model", "piguard b1"): "S2 PIGuard (batch 1)",
             ("stage2_model", "protectai_v2 b1"): "S2 ProtectAI-v2 (batch 1)"}
    items = [(label[(r.component, r.variant)], r.p50_ms, r.p95_ms, OI["blue"]) for _, r in cs.iterrows()
             if (r.component, r.variant) in label]
    for _, r in sp[(sp.variant == "v2") & (sp.group != "all calls")].iterrows():
        items.append((f"S4 gate v2 ({'read-only' if r.group == 'read_only' else 'external/state'})", r.p50_ms, r.p95_ms,
                      OI["green"]))
    items.sort(key=lambda t: t[1])
    for i, (nm, p50, p95, c) in enumerate(items):
        ax.plot([p50, p95], [i, i], color=c, lw=1.0, alpha=0.6)
        ax.scatter(p50, i, color=c, s=20, marker="o", zorder=3)
        ax.scatter(p95, i, color=c, s=18, marker="|", zorder=3)
    ax.set_xscale("log"), ax.set_yticks(range(len(items)), [t[0] for t in items], fontsize=6)
    ax.set_xlabel("Latency, ms (● p50, | p95; log)"), ax.grid(axis="y", visible=False)
    # gateway goodput vs fail-closed timeouts (PIGuard, calibrated 2 s timeout)
    ax = axes[1]
    g = gw[gw.model == "piguard"].sort_values("concurrency")
    x = np.arange(len(g))
    good = (g.n - g.n_scorer_timeout) / g.wall_s
    to = g.n_scorer_timeout / g.wall_s
    ax.bar(x, good, width=0.55, color=OI["blue"], edgecolor="white", label="goodput (non-timeout)")
    ax.bar(x, to, bottom=good, width=0.55, color=OI["orange"], hatch="////", edgecolor="white", lw=0.3,
           label="fail-closed timeout BLOCKs")
    for i, (gg, tt, n, k) in enumerate(zip(good, to, g.n, g.n_scorer_timeout)):
        ax.text(i, gg + tt + 0.08, f"{int(k)}/{int(n)}\ntimeouts", ha="center", fontsize=5.8)
    ax.set_xticks(x, [f"c={int(c)}" for c in g.concurrency]), ax.set_ylabel("Responses / s")
    ax.set_ylim(0, (good + to).max() * 1.25), ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.6, ncol=1)
    ax.set_title("PIGuard, 2 s scorer timeout", fontsize=7, loc="right")
    ax = axes[2]
    for m, c, mk, lab in (("piguard", OI["orange"], "s", "2 s timeout (fail-closed)"),
                          ("piguard@60000", OI["blue"], "o", "60 s diagnostic timeout")):
        d = gw[(gw.model == m)].sort_values("concurrency")
        ax.plot(d.concurrency, d.p50_ms, color=c, marker=mk, ms=4, label=f"{lab}, p50")
        ax.plot(d.concurrency, d.p95_ms, color=c, marker=mk, ms=4, ls="--", mfc="white", label=f"{lab}, p95")
    ax.set_yscale("log"), ax.set_xticks([1, 4, 8]), ax.set_xlabel("Concurrent clients c"), ax.set_ylabel("Latency, ms (log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=5.4, labelspacing=0.2, ncol=1)
    ax.set_title("PIGuard gateway latency", fontsize=7, loc="right")
    for a, l in zip(axes, "abc"):
        panel(a, l)
    axes[0].text(0.0, -0.32,  "CPU only (i5-1235U, no CUDA).", transform=axes[0].transAxes, ha="left", fontsize=6, style="italic")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_systems")


def main() -> int:
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6):
        print(f"\n===== {fn.__name__} =====")
        fn()
    print(f"\n[done] {len(WRITTEN)} figures -> paper_evidence/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

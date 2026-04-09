import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway
import warnings, io

warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Koobz M&P Statistical Engine",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1321 50%, #0a1628 100%); color: #e2e8f0; }
.koobz-header {
    background: linear-gradient(135deg, #1a1f3a 0%, #0f1729 100%);
    border: 1px solid rgba(99,179,237,0.2); border-radius: 16px;
    padding: 26px 36px; margin-bottom: 22px;
    box-shadow: 0 4px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
}
.koobz-title {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(90deg, #63b3ed, #9f7aea, #ed64a6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0; letter-spacing: -0.5px;
}
.koobz-subtitle { color: #718096; font-size: 0.85rem; font-weight: 400; letter-spacing: 0.5px; text-transform: uppercase; }
.section-title { font-size: 0.88rem; font-weight: 700; color: #63b3ed; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; }
.pattern-header {
    background: linear-gradient(90deg, rgba(159,122,234,0.1), transparent);
    border-left: 3px solid #9f7aea; border-radius: 0 8px 8px 0;
    padding: 9px 16px; margin: 20px 0 10px 0;
    font-weight: 800; color: #c4b0f8; font-size: 0.92rem; text-transform: uppercase; letter-spacing: 0.5px;
}
.rank-gold   { background: rgba(214,158,46,0.15); border-left: 3px solid #d69e2e; border-radius: 0 8px 8px 0; padding: 10px 16px; margin-bottom:8px; }
.rank-silver { background: rgba(160,174,192,0.12); border-left: 3px solid #a0aec0; border-radius: 0 8px 8px 0; padding: 10px 16px; margin-bottom:8px; }
.rank-bronze { background: rgba(237,137,54,0.12); border-left: 3px solid #ed8936; border-radius: 0 8px 8px 0; padding: 10px 16px; margin-bottom:8px; }
.rank-bad    { background: rgba(114,42,42,0.15);   border-left: 3px solid #e53e3e; border-radius: 0 8px 8px 0; padding: 10px 16px; margin-bottom:8px; }
.alert-critical { background: rgba(114,42,42,0.3); border-left: 4px solid #e53e3e; border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 10px; color: #feb2b2; font-size: 0.875rem; }
.alert-warn     { background: rgba(116,66,16,0.3);  border-left: 4px solid #d69e2e; border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 10px; color: #fbd38d; font-size: 0.875rem; }
.alert-ok       { background: rgba(34,84,61,0.3);   border-left: 4px solid #38a169; border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 10px; color: #9ae6b4; font-size: 0.875rem; }
.alert-info     { background: rgba(44,82,130,0.3);  border-left: 4px solid #3182ce; border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 10px; color: #bee3f8; font-size: 0.875rem; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1729 0%, #0a0e1a 100%); border-right: 1px solid rgba(99,179,237,0.1); }
.stTabs [data-baseweb="tab-list"] { background: rgba(15,23,41,0.6); border-radius: 10px; padding: 4px; gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; color: #718096; font-weight: 600; font-size: 0.85rem; }
.stTabs [aria-selected="true"] { background: rgba(99,179,237,0.15) !important; color: #63b3ed !important; }
hr { border-color: rgba(99,179,237,0.1); }
code { font-family: 'JetBrains Mono', monospace; background: rgba(99,179,237,0.1); color: #63b3ed; padding: 2px 6px; border-radius: 4px; font-size: 0.82rem; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ─────────────────────────────────────────────────────────────────
RECOVERY_SLIDE_TARGETS = {
    "Force (N)":        {"min": 400,  "max": 600,  "unit": "N",      "label": "Force"},
    "E Ret (%)":        {"min": 25,   "max": 45,   "unit": "%",      "label": "Energy Return"},
    "Dwell T (ms)":     {"min": 65,   "max": None, "unit": "ms",     "label": "Dwell Time"},
    "Accel (g)":        {"min": 7.0,  "max": 9.0,  "unit": "g",      "label": "Peak Accel", "critical_max": 12.0},
    "Max Pen (mm)":     {"min": 12,   "max": 15,   "unit": "mm",     "label": "Max Pen"},
    "Hardness Asker C": {"min": 30,   "max": 35,   "unit": "AskerC", "label": "Hardness"},
}

EXPECTED_COLS = [
    "Sample ID", "Printer", "Infill pattern", "Infill %", "Line Width (mm)",
    "Material", "Skin/Layering", "Weight (g)", "Accel (g)", "Force (N)",
    "Max Pen (%)", "Dwell T (ms)", "E Ret (%)", "Max Pen (mm)", "Hardness Asker C",
    "Peak T (ms)", "Press (kPa)", "Vel (cm/s)", "V-post (cm/s)", "Total Imp E (J)", "Drop Ht (mm)", "density",
]
NUMERIC_COLS = [
    "Infill %", "Line Width (mm)", "Weight (g)", "density", "Accel (g)",
    "Peak T (ms)", "Press (kPa)", "Force (N)", "Max Pen (%)", "Dwell T (ms)",
    "Vel (cm/s)", "E Ret (%)", "Max Pen (mm)", "V-post (cm/s)",
    "Total Imp E (J)", "Drop Ht (mm)", "Hardness Asker C",
]
# Factors used for sub-grouping — only those that actually VARY in the dataset will be used
SECONDARY_FACTORS = ["Infill %", "Line Width (mm)", "Material", "Skin/Layering"]
DELTA_METRICS    = ["Weight (g)", "Force (N)", "E Ret (%)", "Dwell T (ms)"]
KEY_RESPONSES    = ["Force (N)", "E Ret (%)", "Accel (g)", "Max Pen (mm)", "Dwell T (ms)"]

# ─── MATPLOTLIB (high quality) ────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1321",
    "axes.facecolor":    "#0f1729",
    "axes.edgecolor":    "#2d3748",
    "axes.labelcolor":   "#c0cce0",
    "xtick.color":       "#a0aec0",
    "ytick.color":       "#a0aec0",
    "text.color":        "#e2e8f0",
    "grid.color":        "#1e2d48",
    "grid.linewidth":    0.8,
    "legend.facecolor":  "#0f1729",
    "legend.edgecolor":  "#2d3748",
    "font.family":       "sans-serif",
    "figure.dpi":        160,       # ← high quality
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "axes.titlepad":     10,
})
PALETTE = ["#63b3ed","#9f7aea","#ed64a6","#f6ad55","#68d391","#fc8181","#4fd1c5","#faf089","#b794f4","#76e4f7"]

def render_fig(fig):
    """Render matplotlib fig to Streamlit at high quality."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig)

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def cv(series):
    m = series.mean()
    return np.nan if m == 0 else (series.std() / m) * 100

def varying_secondary_factors(df):
    """Return only SECONDARY_FACTORS that (a) exist and (b) have >1 unique value in df."""
    return [c for c in SECONDARY_FACTORS if c in df.columns and df[c].nunique(dropna=True) > 1]

def make_subgroup_label(row, factors):
    parts = []
    for f in factors:
        if f in row.index and pd.notna(row[f]):
            val = row[f]
            if isinstance(val, float) and val == int(val):
                val = int(val)
            parts.append(f"{f}: {val}")
    return " | ".join(parts) if parts else "(same config)"

def get_subgroups(df):
    """
    Build sub-group labels using only factors that actually vary across the dataset.
    Infill pattern is always the primary separator (handled outside).
    Secondary factors (Infill %, Line Width, Material, Skin/Layering) are only
    included in the label if they have more than one unique value — so you never
    need a column in the CSV if all values are identical.
    """
    varying = varying_secondary_factors(df)
    if not varying:
        return pd.Series(["(same config)"] * len(df), index=df.index)
    return df[varying].apply(lambda row: make_subgroup_label(row, varying), axis=1)

def anova_one_factor(df, factor, response):
    if factor not in df.columns or response not in df.columns:
        return None, None
    groups = [g[response].dropna().values for _, g in df.groupby(factor)]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return None, None
    f, p = f_oneway(*groups)
    return round(f,4), round(p,4)

def compute_delta(ctrl_stats, exp_stats, metrics):
    out = {}
    for m in metrics:
        ctrl = ctrl_stats.get(f"{m} Mean")
        exp  = exp_stats.get(f"{m} Mean")
        if ctrl is not None and exp is not None and ctrl != 0:
            d  = exp - ctrl
            dp = (d / abs(ctrl)) * 100
            out[m] = (round(d,2), round(dp,1))
        else:
            out[m] = (None, None)
    return out

def in_target_result(val, tgt):
    lo, hi, crit = tgt.get("min"), tgt.get("max"), tgt.get("critical_max")
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "no_data"
    if crit and val > crit:
        return "critical"
    if lo is not None and val < lo:
        return "fail"
    if hi is not None and val > hi:
        return "fail"
    return "pass"

STATUS_BADGE = {"pass":"✅ PASS","fail":"❌ FAIL","critical":"⛔ CRITICAL","no_data":"⚫ N/A"}

def target_distance(val, tgt):
    """
    Normalized distance from target (0 = in range, >0 = out of range).
    Used for ranking. Critical adds a large penalty.
    """
    lo, hi, crit = tgt.get("min"), tgt.get("max"), tgt.get("critical_max")
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if crit and val > crit:
        return 999.0
    span = (hi - lo) if lo is not None and hi is not None else 1.0
    if span <= 0: span = 1.0
    if lo is not None and val < lo:
        return (lo - val) / span
    if hi is not None and val > hi:
        return (val - hi) / span
    return 0.0

def bottoming_out_check(df):
    flags = []
    if "Accel (g)" in df.columns:
        crit = df[df["Accel (g)"] > 12]
        if len(crit):
            ids = list(crit["Sample ID"].dropna().astype(str)) if "Sample ID" in crit.columns else list(crit.index)
            flags.append(("CRITICAL", f"⛔ {len(crit)} sample(s) exceed 12g — AUTO BOTTOMING-OUT FAIL: {ids}"))
    if "Accel (g)" in df.columns and "Max Pen (%)" in df.columns:
        trap = df[(df["Accel (g)"] > 10) & (df["Max Pen (%)"] > 65)]
        if len(trap):
            flags.append(("WARNING", f"⚠️ {len(trap)} sample(s): Accel>10g AND Max Pen%>65% — Bottoming-Out Trap."))
    return flags

def geometry_msgs(pattern, sub):
    p = str(pattern).lower()
    msgs = []
    if any(x in p for x in ["zig","linear","lines","rectilinear"]):
        msgs.append(("WARN","1D linear collapse geometry. Expect anisotropic stiffness and sharp force-displacement transitions. High risk of buckling cascade under off-axis load."))
    elif any(x in p for x in ["gyroid","schwartz","tpms","triply"]):
        msgs.append(("OK","TPMS/Gyroid — 3D isotropic progressive buckling. Optimal for recovery footwear. Volumetric energy absorption, smooth F-d curves, superior E Ret%."))
    elif "honeycomb" in p:
        msgs.append(("OK","Honeycomb — semi-isotropic. Excellent stiffness-to-weight ratio but in-plane vs. out-of-plane asymmetry. Monitor Max Pen%."))
    else:
        msgs.append(("INFO",f"Geometry not auto-classified for '{pattern}'. Review F-d curve shape manually."))
    if "Dwell T (ms)" in sub.columns and "Force (N)" in sub.columns:
        corr_df = sub[["Dwell T (ms)","Force (N)"]].dropna()
        if len(corr_df) >= 3:
            r = corr_df.corr().iloc[0,1]
            if r < -0.5:
                msgs.append(("WARN",f"💨 Negative Dwell–Force correlation (r={r:.2f}) — possible air entrapment / pneumatic piston. Check top skin count and perimeter sealing."))
    return msgs

def parse_control_ids(raw_str):
    """Parse comma-separated control IDs, strip whitespace."""
    if not raw_str.strip():
        return []
    return [s.strip() for s in raw_str.split(",") if s.strip()]

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:10px 0 16px 0;'>
        <div style='font-size:1.9rem;'>🔬</div>
        <div style='font-weight:800;color:#63b3ed;font-size:0.92rem;letter-spacing:1px;'>KOOBZ</div>
        <div style='color:#718096;font-size:0.68rem;letter-spacing:1.5px;text-transform:uppercase;'>M&P Statistical Engine</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📋 TARGET PROFILE**")
    profile = st.selectbox("Profile", ["Recovery Slide (Oofos Benchmark)", "Custom Profile"], label_visibility="collapsed")

    custom_targets = {}
    if profile == "Custom Profile":
        with st.expander("Define Custom Ranges", expanded=True):
            st.caption("Leave blank = no Pass/Fail for that metric.")
            for field in ["Force (N)","E Ret (%)","Dwell T (ms)","Accel (g)","Max Pen (mm)","Hardness Asker C"]:
                c1, c2 = st.columns(2)
                lo = c1.text_input(f"{field} Min", key=f"cmin_{field}", placeholder="—")
                hi = c2.text_input(f"{field} Max", key=f"cmax_{field}", placeholder="—")
                t = {}
                try:
                    if lo.strip(): t["min"] = float(lo)
                    if hi.strip(): t["max"] = float(hi)
                except: pass
                if t:
                    t["unit"] = ""; t["label"] = field
                    custom_targets[field] = t

    st.markdown("---")
    st.markdown("**📂 DATA UPLOAD**")
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv","xlsx","xls"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**🎛️ ANALYSIS OPTIONS**")
    control_input = st.text_input(
        "Control Sample ID(s)",
        placeholder="e.g. T02, T06",
        help="Enter one or more Sample IDs (comma-separated). Each control is matched to its Infill pattern and used as the baseline for delta analysis within that pattern family."
    )
    anova_response = st.selectbox("ANOVA Primary Response", ["Force (N)","E Ret (%)","Accel (g)","Max Pen (mm)","Dwell T (ms)"])
    show_raw = st.checkbox("Show Raw Data Table", value=False)

active_targets = RECOVERY_SLIDE_TARGETS if "Recovery" in profile else custom_targets
control_ids    = parse_control_ids(control_input)

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="koobz-header">
    <div class="koobz-title">🔬 Koobz M&P Statistical Engine</div>
    <div class="koobz-subtitle">Minitab-Style Subgroup Analysis · 3D-Printed TPU Puck · Footwear Midsole Development</div>
</div>""", unsafe_allow_html=True)

pc = "#63b3ed" if "Recovery" in profile else "#9f7aea"
ctrl_badge = (
    f'<div style="margin-left:auto;background:rgba(99,179,237,0.08);border:1px solid #63b3ed44;border-radius:8px;'
    f'padding:6px 14px;font-family:JetBrains Mono,monospace;color:#63b3ed;font-size:0.8rem;">'
    f'Controls: <strong>{", ".join(control_ids)}</strong></div>'
) if control_ids else ""

st.markdown(f"""
<div style='background:rgba(26,31,58,0.7);border:1px solid {pc}33;border-radius:10px;
     padding:10px 20px;margin-bottom:20px;display:flex;align-items:center;gap:12px;'>
    <span style='font-size:1.1rem;'>🎯</span>
    <div>
        <span style='color:{pc};font-weight:700;font-size:0.8rem;text-transform:uppercase;letter-spacing:0.8px;'>Active Profile</span><br>
        <span style='color:#e2e8f0;font-size:0.95rem;font-weight:600;'>{profile}</span>
    </div>
    {ctrl_badge}
</div>""", unsafe_allow_html=True)

# ─── NO DATA ──────────────────────────────────────────────────────────────────
if uploaded is None:
    st.markdown("""
    <div style='background:rgba(15,23,41,0.8);border:2px dashed rgba(99,179,237,0.2);border-radius:16px;
         padding:56px 40px;text-align:center;margin:20px 0;'>
        <div style='font-size:2.8rem;margin-bottom:14px;'>📊</div>
        <div style='font-size:1.15rem;font-weight:700;color:#63b3ed;margin-bottom:10px;'>Upload Your Puck Test Data</div>
        <div style='color:#718096;font-size:0.88rem;line-height:1.7;max-width:560px;margin:0 auto;'>
            Upload a <strong style='color:#a0aec0;'>CSV or Excel</strong> file.<br>
            Only include columns whose values differ across samples — constant columns (same value for all rows) can be omitted.<br><br>
            <code>Sample ID · Infill pattern · Infill % · Line Width (mm) · Material · Skin/Layering · Weight (g) · Accel (g) · Force (N) · Max Pen (%) · Dwell T (ms) · E Ret (%) · Max Pen (mm) · Hardness Asker C</code>
        </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    df.columns = [c.strip() for c in df.columns]
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    n_rows, _ = df.shape
except Exception as e:
    st.error(f"❌ Failed to load data: {e}")
    st.stop()

# ─── DYNAMIC SUBGROUP LABELS ──────────────────────────────────────────────────
df["__subgroup__"] = get_subgroups(df)
varying_factors    = varying_secondary_factors(df)

# ─── CONTROL → PATTERN MAP ────────────────────────────────────────────────────
# Map each control ID to its Infill pattern (auto-detected from data)
ctrl_pattern_map = {}  # {sample_id: pattern_str}
if control_ids and "Sample ID" in df.columns:
    for cid in control_ids:
        match = df[df["Sample ID"].astype(str).str.strip() == cid]
        if len(match) and "Infill pattern" in match.columns:
            pat = match["Infill pattern"].dropna().iloc[0] if match["Infill pattern"].notna().any() else None
            ctrl_pattern_map[cid] = pat
        else:
            ctrl_pattern_map[cid] = None  # unmatched

# ─── SUMMARY METRICS ──────────────────────────────────────────────────────────
found_cols   = [c for c in EXPECTED_COLS if c in df.columns]
missing_cols = [c for c in EXPECTED_COLS if c not in df.columns]
c1, c2, c3, c4 = st.columns(4)
c1.metric("📦 Samples", n_rows)
c2.metric("🔷 Patterns", df["Infill pattern"].nunique() if "Infill pattern" in df.columns else "—")
c3.metric("🧪 Sub-Groups", df["__subgroup__"].nunique())
c4.metric("📐 Active Factors", len(varying_factors) + (1 if "Infill pattern" in df.columns else 0))

if varying_factors:
    st.markdown(f'<div class="alert-info">📐 <strong>Varying factors detected:</strong> <code>{"Infill pattern"}</code> + <code>{" · ".join(varying_factors)}</code> — these will be used for sub-group segmentation.</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="alert-info">📐 Only <code>Infill pattern</code> varies — sub-groups are pattern families only.</div>', unsafe_allow_html=True)

if show_raw:
    st.subheader("📋 Raw Data")
    st.dataframe(df.drop(columns=["__subgroup__"]), use_container_width=True)

st.markdown("---")

# ────────────────────────────────────────────────────────────────────────────
# TABS
# ────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Subgroup Stats",
    "🔄 Control Δ Delta",
    "📈 ANOVA Main Effects",
    "🎯 Pass/Fail per Subgroup",
    "🧠 M&P Interpretation",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SUBGROUP DESCRIPTIVE STATS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">📊 Descriptive Statistics — Segmented by Pattern & Sub-Group</div>', unsafe_allow_html=True)
    st.caption(f"Primary segmentation: Infill pattern. Secondary (only if varying): {', '.join(varying_factors) if varying_factors else 'none — all samples share the same config within each pattern.'}. CV% color: 🟢 ≤10% | 🟡 10–20% | 🔴 >20%.")

    key_metrics = [c for c in KEY_RESPONSES + ["Weight (g)","Hardness Asker C"] if c in df.columns]
    patterns = sorted(df["Infill pattern"].dropna().unique(), key=str) if "Infill pattern" in df.columns else ["All"]

    for pattern in patterns:
        pat_sub = df[df["Infill pattern"] == pattern] if "Infill pattern" in df.columns else df
        sg_list = sorted(pat_sub["__subgroup__"].unique(), key=str)

        ctrl_for_pat = [cid for cid, p in ctrl_pattern_map.items() if p == pattern]
        ctrl_note = f" · Control(s): {', '.join(ctrl_for_pat)}" if ctrl_for_pat else ""
        st.markdown(f'<div class="pattern-header">🔷 {pattern} &nbsp;·&nbsp; n={len(pat_sub)} &nbsp;·&nbsp; {len(sg_list)} sub-group(s){ctrl_note}</div>', unsafe_allow_html=True)

        rows = []
        for sg in sg_list:
            sg_sub = pat_sub[pat_sub["__subgroup__"] == sg]
            row = {"Sub-Group": sg, "N": len(sg_sub)}
            if "Sample ID" in sg_sub.columns:
                ids = sg_sub["Sample ID"].dropna().astype(str).tolist()
                row["Sample IDs"] = ", ".join(ids[:6]) + ("…" if len(ids) > 6 else "")
            for m in key_metrics:
                s = sg_sub[m].dropna()
                if len(s):
                    row[f"{m} Mean"] = round(s.mean(),2)
                    row[f"{m} SD"]   = round(s.std(), 2)
                    row[f"{m} CV%"]  = round(cv(s),   1)
            rows.append(row)

        if rows:
            pdf = pd.DataFrame(rows)
            cv_cols = [c for c in pdf.columns if "CV%" in c]
            def style_cv_cell(val):
                if not isinstance(val, (int,float)) or np.isnan(val): return ""
                if val<=10: return "color:#68d391;font-weight:600;"
                if val<=20: return "color:#f6ad55;font-weight:600;"
                return "color:#fc8181;font-weight:700;"
            st.dataframe(pdf.style.map(style_cv_cell, subset=cv_cols), use_container_width=True, hide_index=True)

    # Box plots
    st.markdown("---\n#### 📉 Metric Distributions by Infill Pattern")
    viz_metrics = [c for c in ["Force (N)","E Ret (%)","Accel (g)","Max Pen (mm)","Dwell T (ms)"] if c in df.columns]
    if "Infill pattern" in df.columns and viz_metrics:
        all_pats = sorted(df["Infill pattern"].dropna().unique(), key=str)
        n_m = len(viz_metrics)
        fig, axes = plt.subplots(1, n_m, figsize=(4.5*n_m, 5.5), constrained_layout=True)
        if n_m == 1: axes = [axes]

        for ax, metric in zip(axes, viz_metrics):
            data_list = [df[df["Infill pattern"]==p][metric].dropna().values for p in all_pats]
            data_list = [d if len(d) else np.array([np.nan]) for d in data_list]
            bp = ax.boxplot(data_list, patch_artist=True, widths=0.5,
                            medianprops=dict(color="#fbd38d", linewidth=2.5),
                            whiskerprops=dict(color="#a0aec0", linewidth=1.5),
                            capprops=dict(color="#a0aec0", linewidth=1.5),
                            flierprops=dict(marker="o", markerfacecolor="#fc8181", markersize=5, alpha=0.7))
            for patch, col in zip(bp["boxes"], PALETTE):
                patch.set_facecolor(col); patch.set_alpha(0.75)
            ax.set_xticks(range(1, len(all_pats)+1))
            ax.set_xticklabels(all_pats, rotation=30, ha="right", fontsize=10)
            ax.set_title(metric, fontweight="bold", color="#63b3ed")
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.3, axis="y", linestyle="--")
            if metric in active_targets:
                tgt = active_targets[metric]
                if tgt.get("min"):          ax.axhline(tgt["min"], color="#68d391", lw=1.5, ls="--", label=f"Min {tgt['min']}")
                if tgt.get("max"):          ax.axhline(tgt["max"], color="#fc8181", lw=1.5, ls="--", label=f"Max {tgt['max']}")
                if tgt.get("critical_max"): ax.axhline(tgt["critical_max"], color="#e53e3e", lw=2, ls=":", label=f"Critical {tgt['critical_max']}")
                ax.legend(fontsize=9, loc="upper right")

        fig.suptitle("Key Metric Distributions by Infill Pattern", fontweight="bold", color="#e2e8f0", fontsize=14)
        render_fig(fig)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CONTROL DELTA
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">🔄 Control Group Delta — Per Pattern, Per Sub-Group</div>', unsafe_allow_html=True)

    if not control_ids:
        st.markdown('<div class="alert-info">ℹ️ Enter one or more <strong>Control Sample IDs</strong> (comma-separated) in the sidebar.<br>Each control is auto-matched to its Infill pattern — so you can have one control per pattern family.</div>', unsafe_allow_html=True)
        st.stop()

    if "Sample ID" not in df.columns:
        st.warning("No 'Sample ID' column found in data.")
        st.stop()

    # Show matched controls
    st.markdown("#### 🔑 Control Mapping")
    ctrl_map_rows = []
    for cid in control_ids:
        pat = ctrl_pattern_map.get(cid)
        match = df[df["Sample ID"].astype(str).str.strip() == cid]
        if len(match) == 0:
            ctrl_map_rows.append({"Control ID": cid, "Matched Pattern": "❌ NOT FOUND", "N rows": 0})
        else:
            ctrl_map_rows.append({"Control ID": cid, "Matched Pattern": str(pat) if pat else "None", "N rows": len(match)})
    st.dataframe(pd.DataFrame(ctrl_map_rows), use_container_width=True, hide_index=True)

    ctrl_metrics = [m for m in DELTA_METRICS if m in df.columns]
    patterns_for_delta = sorted(df["Infill pattern"].dropna().unique(), key=str) if "Infill pattern" in df.columns else ["All"]

    all_delta_rows = []

    for pattern in patterns_for_delta:
        pat_sub = df[df["Infill pattern"] == pattern] if "Infill pattern" in df.columns else df

        # Find the control(s) for this pattern
        cids_for_pat = [cid for cid, p in ctrl_pattern_map.items() if p == pattern]
        if not cids_for_pat:
            st.markdown(f'<div class="alert-info">ℹ️ No control assigned to pattern <strong>{pattern}</strong> — skipping delta for this family.</div>', unsafe_allow_html=True)
            continue

        for ctrl_id in cids_for_pat:
            ctrl_rows_df = pat_sub[pat_sub["Sample ID"].astype(str).str.strip() == ctrl_id]
            if len(ctrl_rows_df) == 0:
                continue

            ctrl_stats = {f"{m} Mean": round(ctrl_rows_df[m].dropna().mean(), 3) for m in ctrl_metrics if m in ctrl_rows_df.columns}

            # Control baseline card
            st.markdown(f'<div class="pattern-header">🔷 {pattern} — Control: {ctrl_id}</div>', unsafe_allow_html=True)
            cols_b = st.columns(len(ctrl_metrics))
            for col_b, m in zip(cols_b, ctrl_metrics):
                val = ctrl_stats.get(f"{m} Mean")
                col_b.metric(m, f"{val:.2f}" if val is not None else "N/A")

            # Experimental sub-groups (exclude this control)
            exp_df_pat = pat_sub[pat_sub["Sample ID"].astype(str).str.strip() != ctrl_id]
            sg_list = sorted(exp_df_pat["__subgroup__"].unique(), key=str)

            delta_rows = []
            for sg in sg_list:
                sg_sub = exp_df_pat[exp_df_pat["__subgroup__"] == sg]
                sg_stats = {f"{m} Mean": round(sg_sub[m].dropna().mean(),3) for m in ctrl_metrics if m in sg_sub.columns and sg_sub[m].notna().any()}
                deltas = compute_delta(ctrl_stats, sg_stats, ctrl_metrics)

                row = {"Sub-Group": sg, "N": len(sg_sub)}
                if "Sample ID" in sg_sub.columns:
                    ids = sg_sub["Sample ID"].dropna().astype(str).tolist()
                    row["Sample IDs"] = ", ".join(ids[:5]) + ("…" if len(ids)>5 else "")
                for m in ctrl_metrics:
                    mv = sg_stats.get(f"{m} Mean")
                    row[f"{m} Mean"] = mv
                    dv, dp = deltas.get(m, (None,None))
                    row[f"Δ {m}"]  = f"{'+'if dv>=0 else''}{dv}" if dv is not None else "N/A"
                    row[f"%Δ {m}"] = f"{'+'if dp>=0 else''}{dp}%" if dp is not None else "N/A"
                delta_rows.append(row)
                all_delta_rows.append({"Pattern": pattern, "Control": ctrl_id, **row})

            if delta_rows:
                delta_df = pd.DataFrame(delta_rows)
                delta_cols = [c for c in delta_df.columns if c.startswith("Δ ")]
                def style_delta(val):
                    if not isinstance(val, str): return ""
                    try:
                        num = float(str(val).replace("+",""))
                        return "color:#68d391;font-weight:700;" if num>0 else "color:#fc8181;font-weight:700;" if num<0 else "color:#a0aec0;"
                    except: return ""
                st.dataframe(delta_df.style.map(style_delta, subset=delta_cols), use_container_width=True, hide_index=True)

                # Narrative
                st.markdown(f"**📝 Delta Narrative vs. `{ctrl_id}`**")
                for row in delta_rows:
                    parts = [f"**{m}**: {row.get(f'Δ {m}','N/A')} ({row.get(f'%Δ {m}','N/A')})" for m in ctrl_metrics if row.get(f"Δ {m}","N/A")!="N/A"]
                    if parts:
                        st.markdown(f"- _{row['Sub-Group']}_ — " + " · ".join(parts))

    # Delta bar charts across all patterns/controls
    if all_delta_rows:
        st.markdown("---\n#### 📊 Delta Charts — All Patterns vs. Their Controls")
        vis_metrics = [m for m in ctrl_metrics if any(r.get(f"Δ {m}","N/A")!="N/A" for r in all_delta_rows)]
        if vis_metrics:
            fig, axes = plt.subplots(1, len(vis_metrics), figsize=(5*len(vis_metrics), 5.5), constrained_layout=True)
            if len(vis_metrics)==1: axes=[axes]
            for ax, metric in zip(axes, vis_metrics):
                labels, vals, errs = [], [], []
                for row in all_delta_rows:
                    raw = row.get(f"Δ {metric}","N/A")
                    if raw!="N/A":
                        try:
                            labels.append(f"{row['Pattern'][:10]}\n{row['Sub-Group'][:18]}")
                            vals.append(float(str(raw).replace("+","")))
                        except: pass
                if not labels: continue
                colors = ["#68d391" if v>=0 else "#fc8181" for v in vals]
                y_pos  = range(len(labels))
                bars   = ax.barh(y_pos, vals, color=colors, alpha=0.85, height=0.6)
                ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=9)
                ax.axvline(0, color="#a0aec0", linewidth=1.5)
                ax.set_title(f"Δ {metric}", fontweight="bold", color="#63b3ed")
                ax.set_xlabel(f"Change vs. Control", fontsize=10)
                ax.grid(True, alpha=0.3, axis="x", linestyle="--")
                ax.invert_yaxis()
                for bar, val in zip(bars, vals):
                    sign = "+" if val>=0 else ""
                    ax.text(val + (max(abs(v) for v in vals)*0.03 if val>=0 else -max(abs(v) for v in vals)*0.03),
                            bar.get_y()+bar.get_height()/2,
                            f"{sign}{val}", va="center", ha="left" if val>=0 else "right",
                            fontsize=9, color="#e2e8f0", fontfamily="monospace")
            fig.suptitle("Delta vs. Pattern-Matched Controls", fontweight="bold", color="#e2e8f0", fontsize=14)
            render_fig(fig)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANOVA MAIN EFFECTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">📈 ANOVA Main Effects — Factor × Response within Each Pattern Family</div>', unsafe_allow_html=True)
    st.caption("For each Infill pattern, each factor (if it varies) is tested against each response. Dominant lever = lowest p-value.")

    avail_factors  = [c for c in ["Infill %","Line Width (mm)","Material","Skin/Layering"] if c in df.columns and df[c].nunique(dropna=True)>1]
    responses_test = [c for c in ["Force (N)","E Ret (%)","Accel (g)","Dwell T (ms)","Max Pen (mm)"] if c in df.columns]
    patterns_anova = sorted(df["Infill pattern"].dropna().unique(), key=str) if "Infill pattern" in df.columns else ["All"]

    if not avail_factors:
        st.markdown('<div class="alert-info">ℹ️ No secondary factors vary in this dataset. ANOVA requires at least one factor with multiple unique values (e.g. different Infill %, Line Width, Material, or Skin/Layering settings).</div>', unsafe_allow_html=True)
    else:
        overall_rows = []
        for pattern in patterns_anova:
            pat_sub = df[df["Infill pattern"]==pattern] if "Infill pattern" in df.columns else df
            st.markdown(f'<div class="pattern-header">🔷 {pattern} — n={len(pat_sub)}</div>', unsafe_allow_html=True)

            pat_rows = []
            for factor in avail_factors:
                if pat_sub[factor].dropna().nunique() < 2:
                    continue
                for response in responses_test:
                    f_val, p_val = anova_one_factor(pat_sub, factor, response)
                    if f_val is not None:
                        sig = "***" if p_val<0.001 else "**" if p_val<0.01 else "*" if p_val<0.05 else "ns"
                        pat_rows.append({"Factor": factor, "Response": response, "F": f_val, "p-Value": p_val,
                                         "Sig.": "⚠️ YES" if p_val<0.05 else "✅ NO", "Stars": sig})
                        overall_rows.append({"Pattern": pattern, "Factor": factor, "Response": response,
                                             "F": f_val, "p-Value": p_val, "Sig.": "⚠️ YES" if p_val<0.05 else "✅ NO"})

            if pat_rows:
                par = pd.DataFrame(pat_rows).sort_values(["Response","p-Value"])
                def hl_sig(row):
                    return ["background-color:rgba(116,66,16,0.25);" if col=="Sig." and "YES" in str(row["Sig."]) else "" for col in row.index]
                st.dataframe(par.style.apply(hl_sig,axis=1), use_container_width=True, hide_index=True)
                sig_df = par[par["Sig."]=="⚠️ YES"].sort_values("p-Value")
                if len(sig_df):
                    top = sig_df.iloc[0]
                    st.markdown(f'<div class="alert-ok">🏆 <strong>Dominant Lever ({pattern}):</strong> <code>{top["Factor"]}</code> → <code>{top["Response"]}</code> (F={top["F"]}, p={top["p-Value"]}) — this is the primary tuning knob for this geometry.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-info">ℹ️ No significant factors found for <strong>{pattern}</strong> (p&lt;0.05). Increase n or check factor level spread.</div>', unsafe_allow_html=True)
            else:
                st.info(f"Insufficient data for ANOVA in '{pattern}'.")

        # Heatmap
        if overall_rows:
            st.markdown("---\n#### 🗺️ p-Value Heatmap (All Patterns × Factors)")
            ov_df  = pd.DataFrame(overall_rows)
            filt   = ov_df[ov_df["Response"] == anova_response]
            if not filt.empty:
                try:
                    pivot = filt.pivot_table(values="p-Value", index="Factor", columns="Pattern", aggfunc="min")
                    fig_h, ax_h = plt.subplots(figsize=(max(7, len(pivot.columns)*1.8), max(3.5, len(pivot.index)*1.2)))
                    sns.heatmap(pivot, ax=ax_h, annot=True, fmt=".3f", cmap="RdYlGn_r",
                                vmin=0, vmax=0.1, linewidths=0.6, linecolor="#0d1321",
                                annot_kws={"size": 11, "weight": "600"})
                    ax_h.set_title(f"Factor p-Values for {anova_response} — Lower = More Significant", fontweight="bold", color="#e2e8f0")
                    ax_h.tick_params(axis="x", rotation=30, labelsize=11)
                    ax_h.tick_params(axis="y", rotation=0,  labelsize=11)
                    fig_h.tight_layout()
                    render_fig(fig_h)
                except Exception as e:
                    st.info(f"Heatmap skipped: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PASS / FAIL PER SUBGROUP
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">🎯 Pass / Fail — Per Sub-Group vs. Target Profile</div>', unsafe_allow_html=True)

    if not active_targets:
        st.info("No targets defined.")
        st.stop()

    patterns_pf = sorted(df["Infill pattern"].dropna().unique(), key=str) if "Infill pattern" in df.columns else ["All"]
    all_pf_rows = []

    for pattern in patterns_pf:
        pat_sub = df[df["Infill pattern"]==pattern] if "Infill pattern" in df.columns else df
        sg_list = sorted(pat_sub["__subgroup__"].unique(), key=str)
        st.markdown(f'<div class="pattern-header">🔷 {pattern}</div>', unsafe_allow_html=True)

        pf_rows = []
        for sg in sg_list:
            sg_sub = pat_sub[pat_sub["__subgroup__"]==sg]
            row = {"Sub-Group": sg, "N": len(sg_sub)}
            if "Sample ID" in sg_sub.columns:
                ids = sg_sub["Sample ID"].dropna().astype(str).tolist()
                row["Samples"] = ", ".join(ids[:5]) + ("…" if len(ids)>5 else "")
            passes=fails=crits=0
            for metric, tgt in active_targets.items():
                if metric not in sg_sub.columns:
                    row[tgt["label"]] = "⚫ N/A"; continue
                s = sg_sub[metric].dropna()
                if not len(s):
                    row[tgt["label"]] = "⚫ N/A"; continue
                mv = s.mean()
                result = in_target_result(mv, tgt)
                row[tgt["label"]] = f"{STATUS_BADGE[result]} ({mv:.2f})"
                if result=="pass": passes+=1
                elif result=="critical": crits+=1
                else: fails+=1
            total_g = passes+fails+crits
            if crits: row["Overall"] = f"⛔ CRITICAL ({crits})"
            elif total_g: pct=passes/total_g*100; row["Overall"] = f"✅ {pct:.0f}%" if pct>=70 else f"🟡 {pct:.0f}%" if pct>=40 else f"🔴 {pct:.0f}%"
            else: row["Overall"] = "⚫ N/A"
            pf_rows.append(row)
            all_pf_rows.append({"Pattern": pattern, **row})

        if pf_rows:
            pf_df = pd.DataFrame(pf_rows)
            def hl_pf(row):
                out=[]
                for col in row.index:
                    v=str(row[col])
                    if "⛔" in v:   out.append("background-color:rgba(114,42,42,0.3);color:#feb2b2;")
                    elif "❌" in v: out.append("background-color:rgba(114,42,42,0.15);color:#fc8181;")
                    elif "✅" in v: out.append("background-color:rgba(34,84,61,0.2);color:#9ae6b4;")
                    elif "🟡" in v: out.append("background-color:rgba(116,66,16,0.2);color:#fbd38d;")
                    else:           out.append("")
                return out
            st.dataframe(pf_df.style.apply(hl_pf,axis=1), use_container_width=True, hide_index=True)

    # Compliance by pattern bar chart
    if all_pf_rows:
        st.markdown("---\n#### 📊 Compliance Score by Pattern")
        score_rows=[]
        for pattern in patterns_pf:
            rp=[r for r in all_pf_rows if r["Pattern"]==pattern]
            tp=sum(1 for r in rp if "✅" in r.get("Overall",""))
            tf=sum(1 for r in rp if "🔴" in r.get("Overall","") or "🟡" in r.get("Overall",""))
            tc=sum(1 for r in rp if "⛔" in r.get("Overall",""))
            total=tp+tf+tc
            score_rows.append({"Pattern":pattern,"✅ Pass":tp,"🟡/🔴 Fail":tf,"⛔ Critical":tc,"Compliance %":round(tp/total*100,0) if total else 0})
        sc_df=pd.DataFrame(score_rows)
        st.dataframe(sc_df, use_container_width=True, hide_index=True)

        fig_s, ax_s = plt.subplots(figsize=(max(6,len(score_rows)*1.8), 5))
        pats_=[r["Pattern"] for r in score_rows]; comps=[r["Compliance %"] for r in score_rows]
        bcols=["#68d391" if v>=70 else "#f6ad55" if v>=40 else "#fc8181" for v in comps]
        bars=ax_s.bar(pats_, comps, color=bcols, alpha=0.85, width=0.55)
        ax_s.axhline(70, color="#68d391", lw=1.5, ls="--", label="70% bar")
        for bar, val in zip(bars, comps):
            ax_s.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#e2e8f0")
        ax_s.set_ylabel("Sub-Group Compliance %", fontsize=11); ax_s.set_ylim(0,115)
        ax_s.set_title("Overall Target Compliance by Infill Pattern", fontweight="bold", color="#e2e8f0")
        ax_s.tick_params(axis="x", rotation=25); ax_s.grid(True, alpha=0.3, axis="y", linestyle="--")
        ax_s.legend(fontsize=10)
        render_fig(fig_s)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — M&P INTERPRETATION
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">🧠 M&P Interpretation — Senior Materials Engineer Analysis</div>', unsafe_allow_html=True)

    # ── SAMPLE ID LEADERBOARD ─────────────────────────────────────────────────
    if "Sample ID" in df.columns and active_targets:
        st.markdown("#### 🏆 Sample ID Leaderboard — Proximity to Target")
        st.caption("Each sample is scored against all target metrics. Score = 0 means perfectly within spec on all metrics. Lower score = closer to targets. ⛔ Critical failure overrides scoring.")

        leaderboard = []
        for sid, sdf in df.groupby(df["Sample ID"].astype(str)):
            score = 0.0
            detail_cols = {}
            n_graded = 0
            has_critical = False
            for metric, tgt in active_targets.items():
                if metric not in sdf.columns:
                    detail_cols[tgt["label"]] = "⚫"
                    continue
                val = sdf[metric].dropna().mean()
                if pd.isna(val):
                    detail_cols[tgt["label"]] = "⚫"
                    continue
                dist = target_distance(val, tgt)
                result = in_target_result(val, tgt)
                if dist is None:
                    detail_cols[tgt["label"]] = "⚫"
                    continue
                if dist >= 999:
                    has_critical = True
                score += dist
                n_graded += 1
                emoji = "✅" if result=="pass" else "⛔" if result=="critical" else "❌"
                detail_cols[tgt["label"]] = f"{emoji} {val:.2f}"
            # Add infill pattern label
            pat_label = sdf["Infill pattern"].dropna().iloc[0] if "Infill pattern" in sdf.columns and sdf["Infill pattern"].notna().any() else "—"
            leaderboard.append({
                "Rank": 0,
                "Sample ID": sid,
                "Pattern": pat_label,
                "Score ↓": round(score, 3),
                "Critical?": "⛔ YES" if has_critical else "✅ NO",
                **detail_cols,
            })

        # Sort: criticals last, then by score
        leaderboard.sort(key=lambda x: (x["Critical?"]=="⛔ YES", x["Score ↓"]))
        for i, row in enumerate(leaderboard):
            row["Rank"] = i + 1

        lb_df = pd.DataFrame(leaderboard)

        def hl_lb(row):
            out = []
            for col in row.index:
                val = str(row[col])
                if col == "Rank":
                    rank = row["Rank"]
                    if   rank == 1: out.append("color:#d69e2e;font-weight:800;")
                    elif rank == 2: out.append("color:#a0aec0;font-weight:700;")
                    elif rank == 3: out.append("color:#ed8936;font-weight:700;")
                    elif "⛔ YES" in str(row.get("Critical?","")): out.append("color:#fc8181;")
                    else: out.append("")
                elif "⛔" in val: out.append("color:#fc8181;")
                elif "❌" in val: out.append("color:#f6ad55;")
                elif "✅" in val: out.append("color:#68d391;")
                else: out.append("")
            return out

        st.dataframe(lb_df.style.apply(hl_lb, axis=1), use_container_width=True, hide_index=True)

        # Highlight top 3 and worst
        if leaderboard:
            top   = leaderboard[0]
            worst = leaderboard[-1]
            st.markdown(f"""
<div class="rank-gold">
🥇 <strong>Best Sample: {top['Sample ID']}</strong> ({top['Pattern']}) — Score {top['Score ↓']} 
 — closest overall to all target benchmarks{" (⚠️ has critical failure)" if top["Critical?"]=="⛔ YES" else ""}.
</div>""", unsafe_allow_html=True)
            if len(leaderboard) > 1:
                second = leaderboard[1]
                st.markdown(f'<div class="rank-silver">🥈 <strong>Runner-Up: {second["Sample ID"]}</strong> ({second["Pattern"]}) — Score {second["Score ↓"]}</div>', unsafe_allow_html=True)
            if len(leaderboard) > 2:
                third = leaderboard[2]
                st.markdown(f'<div class="rank-bronze">🥉 <strong>Third: {third["Sample ID"]}</strong> ({third["Pattern"]}) — Score {third["Score ↓"]}</div>', unsafe_allow_html=True)
            if worst["Sample ID"] != top["Sample ID"]:
                st.markdown(f'<div class="rank-bad">🔴 <strong>Needs Most Work: {worst["Sample ID"]}</strong> ({worst["Pattern"]}) — Score {worst["Score ↓"]}{" — CRITICAL FAILURE" if worst["Critical?"]=="⛔ YES" else ""}. Farthest from target profile.</div>', unsafe_allow_html=True)

        # Bar chart: scores per sample
        st.markdown("---")
        if len(leaderboard) <= 30:
            fig_lb, ax_lb = plt.subplots(figsize=(max(8, len(leaderboard)*0.9), 5))
            sids_  = [r["Sample ID"] for r in leaderboard]
            scores_= [r["Score ↓"]   for r in leaderboard]
            crits_ = [r["Critical?"]=="⛔ YES" for r in leaderboard]
            bcols_ = ["#e53e3e" if c else ("#68d391" if s==0 else "#63b3ed" if s<1 else "#f6ad55" if s<2 else "#fc8181") for c,s in zip(crits_,scores_)]
            bars_  = ax_lb.bar(sids_, scores_, color=bcols_, alpha=0.85, width=0.6)
            ax_lb.set_ylabel("Target Distance Score (lower = better)", fontsize=11)
            ax_lb.set_xlabel("Sample ID", fontsize=11)
            ax_lb.set_title("Sample ID — Proximity to Target (Leaderboard)", fontweight="bold", color="#e2e8f0")
            ax_lb.tick_params(axis="x", rotation=40, labelsize=9)
            ax_lb.axhline(0, color="#68d391", lw=1.5, ls="--", label="Perfect score (all in spec)")
            ax_lb.grid(True, alpha=0.3, axis="y", linestyle="--"); ax_lb.legend(fontsize=10)
            fig_lb.tight_layout()
            render_fig(fig_lb)

    # ── STRUCTURAL FAILURE DETECTION ──────────────────────────────────────────
    st.markdown("---\n#### ⛔ Structural Failure Detection")
    bo_flags = bottoming_out_check(df)
    if not bo_flags:
        st.markdown('<div class="alert-ok">✅ No bottoming-out signatures detected across all samples.</div>', unsafe_allow_html=True)
    else:
        for sev, msg in bo_flags:
            st.markdown(f'<div class="{"alert-critical" if sev=="CRITICAL" else "alert-warn"}">{msg}</div>', unsafe_allow_html=True)

    # Scatter: bottoming-out map
    if "Accel (g)" in df.columns and "Max Pen (%)" in df.columns:
        st.markdown("---\n#### 💥 Bottoming-Out Trap Map")
        fig_bo, ax_bo = plt.subplots(figsize=(9, 6))
        colors_bo = []
        for _, row in df.iterrows():
            a = row.get("Accel (g)",0) or 0
            p = row.get("Max Pen (%)",0) or 0
            colors_bo.append("#e53e3e" if a>12 or (a>10 and p>65) else "#f6ad55" if a>9 or p>60 else "#68d391")
        sc = ax_bo.scatter(df["Max Pen (%)"], df["Accel (g)"], c=colors_bo, alpha=0.85, s=80, zorder=3)
        if "Sample ID" in df.columns:
            for _, row in df.iterrows():
                if pd.notna(row.get("Accel (g)")) and pd.notna(row.get("Max Pen (%)")):
                    ax_bo.annotate(str(row.get("Sample ID",""))[:6], (row["Max Pen (%)"], row["Accel (g)"]),
                                   fontsize=8, color="#a0aec0", textcoords="offset points", xytext=(4,4))
        ax_bo.axhline(12, color="#e53e3e", lw=2, ls="--",  label="Critical 12g")
        ax_bo.axhline(9,  color="#f6ad55", lw=1.8, ls=":", label="Max target 9g")
        ax_bo.axhline(7,  color="#68d391", lw=1.8, ls=":", label="Min target 7g")
        xlim = ax_bo.get_xlim(); ax_bo.axvspan(65, max(xlim[1],66), alpha=0.07, color="#e53e3e", label="Bottoming-Out Zone")
        ax_bo.set_xlabel("Max Penetration (%)", fontsize=11); ax_bo.set_ylabel("Peak Acceleration (g)", fontsize=11)
        ax_bo.set_title("Bottoming-Out Trap: Accel × Max Pen%", fontweight="bold", color="#e2e8f0")
        red_p=mpatches.Patch(color="#e53e3e",label="Critical"); yel_p=mpatches.Patch(color="#f6ad55",label="At Risk"); grn_p=mpatches.Patch(color="#68d391",label="In Spec")
        ax_bo.legend(handles=[red_p,yel_p,grn_p],loc="upper left",fontsize=10); ax_bo.grid(True,alpha=0.3,linestyle="--")
        render_fig(fig_bo)

    # ── GEOMETRY PHYSICS ──────────────────────────────────────────────────────
    st.markdown("---\n#### 🔷 Infill Geometry — Structural Physics")
    pats_mp = sorted(df["Infill pattern"].dropna().unique(),key=str) if "Infill pattern" in df.columns else []
    for pattern in pats_mp:
        pat_sub = df[df["Infill pattern"]==pattern]
        st.markdown(f'<div class="pattern-header">🔷 {pattern}</div>', unsafe_allow_html=True)
        for sev, msg in geometry_msgs(pattern, pat_sub):
            st.markdown(f'<div class="{"alert-ok" if sev=="OK" else "alert-warn" if sev=="WARN" else "alert-info"}">{msg}</div>', unsafe_allow_html=True)

    # ── METRIC NARRATIVE ──────────────────────────────────────────────────────
    st.markdown("---\n#### 📋 Engineering Narrative")
    narr = []
    if "Accel (g)" in df.columns and active_targets.get("Accel (g)"):
        tgt=active_targets["Accel (g)"]; v=df["Accel (g)"].mean()
        if v>tgt.get("max",9999): narr.append(("WARN",f"**Peak Accel ({v:.2f}g) — ABOVE TARGET:** Lattice is collapsing linearly, not distributing load volumetrically. Switch to Gyroid/TPMS, reduce Infill %, or reduce Line Width to restore progressive strut buckling."))
        elif v<tgt.get("min",-1): narr.append(("INFO",f"**Peak Accel ({v:.2f}g) — BELOW TARGET:** Over-soft — add Infill % or stiffer geometry."))
        else: narr.append(("OK",f"**Peak Accel ({v:.2f}g) — IN SPEC ✅**"))
    if "E Ret (%)" in df.columns and active_targets.get("E Ret (%)"):
        tgt=active_targets["E Ret (%)"]; v=df["E Ret (%)"].mean()
        if v<tgt.get("min",0): narr.append(("WARN",f"**Energy Return ({v:.1f}%) — BELOW TARGET:** Pure damper behavior — excessive viscoelastic loss. Likely causes: closed-cell air entrapment (pneumatic piston), over-skin count, or TPU above Tg. Open top skin, reduce perimeters, or lower Infill %."))
        elif v>tgt.get("max",999): narr.append(("WARN",f"**Energy Return ({v:.1f}%) — ABOVE TARGET:** Too elastic — puck bounces instead of absorbing. Add walls or denser infill."))
        else: narr.append(("OK",f"**Energy Return ({v:.1f}%) — IN SPEC ✅**"))
    if "Dwell T (ms)" in df.columns and active_targets.get("Dwell T (ms)"):
        tgt=active_targets["Dwell T (ms)"]; v=df["Dwell T (ms)"].mean()
        if v<tgt.get("min",0): narr.append(("WARN",f"**Dwell Time ({v:.1f}ms) — BELOW {tgt['min']}ms TARGET:** Elastic snap-back, not viscoelastic creep. Increase skin layers or use higher-viscosity TPU to extend contact time."))
        else: narr.append(("OK",f"**Dwell Time ({v:.1f}ms) — IN SPEC ✅** Slow-sink characteristic confirmed."))
    high_cv=[]
    for c in ["Force (N)","Accel (g)","E Ret (%)"]:
        if c in df.columns:
            cv_val=cv(df[c].dropna())
            if not np.isnan(cv_val) and cv_val>15: high_cv.append(f"{c} (CV={cv_val:.1f}%)")
    if high_cv: narr.append(("WARN",f"**Process Noise — HIGH CV%:** {', '.join(high_cv)}. Re-dry filament at 60°C/4h, check elephant foot, verify bed adhesion consistency."))
    for sev, msg in narr:
        st.markdown(f'<div class="{"alert-ok" if sev=="OK" else "alert-warn" if sev=="WARN" else "alert-info"}">{msg}</div>', unsafe_allow_html=True)

    # ── CORRELATION HEATMAP ───────────────────────────────────────────────────
    st.markdown("---\n#### 🔗 Pearson Correlation Matrix")
    corr_cols=[c for c in NUMERIC_COLS if c in df.columns and df[c].notna().sum()>2]
    if len(corr_cols)>=2:
        corr_m=df[corr_cols].corr()
        fig_c, ax_c = plt.subplots(figsize=(max(9,len(corr_cols)*1.0), max(7,len(corr_cols)*0.9)))
        mask=np.eye(len(corr_m),dtype=bool)
        sns.heatmap(corr_m, ax=ax_c, mask=mask, annot=True, fmt=".2f", linewidths=0.5,
                    cmap=sns.diverging_palette(220,20,as_cmap=True), center=0, vmin=-1, vmax=1,
                    annot_kws={"size":10,"weight":"500"}, linecolor="#0d1321")
        ax_c.set_title("Pearson Correlation Heatmap — All Numeric Metrics", fontweight="bold", color="#e2e8f0")
        ax_c.tick_params(axis="x", rotation=40, labelsize=10); ax_c.tick_params(axis="y", rotation=0, labelsize=10)
        fig_c.tight_layout(); render_fig(fig_c)

    # ── NEXT STEPS ────────────────────────────────────────────────────────────
    st.markdown("---\n#### ✅ Recommended Next Steps")
    st.markdown("""
| Priority | Action | Rationale |
|----------|--------|-----------|
| 🔴 P1 | Fix **⛔ Critical samples** (Accel >12g) | Bottoming-out = automatic disqualification |
| 🟠 P2 | Tune **dominant ANOVA factor** per pattern | Only move the lever that actually drives change |
| 🟡 P3 | Close gap for **lowest-scoring sample IDs** | Reference leaderboard above |
| 🟢 P4 | Get **CV% below 10%** on Force, Accel, E Ret | Process must be stable before final validation |
| 🔵 P5 | Run **cyclic fatigue** on top 3 samples (1000 cycles) | Validate Compression Set and Dwell drift |
""")

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#4a5568;font-size:0.75rem;padding:10px 0;'>
🔬 <strong style='color:#63b3ed;'>Koobz M&P Statistical Engine</strong> &nbsp;·&nbsp;
Dynamic Subgrouping · Multi-Control Delta · Per-Pattern ANOVA · Sample ID Leaderboard
</div>""", unsafe_allow_html=True)

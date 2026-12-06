"""
🎓 Personalised Learning Analytics: Can We Predict Student Dropout?
Author: Anuja Gaikwad · MSc Data Science (Distinction), Coventry University

A reproducible re-analysis of an earlier PySpark project: data exploration, a correct machine-learning
pipeline, a live demonstration of SMOTE data leakage, clustering, and lessons for trustworthy education analytics.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Personalised Learning Analytics · Dropout Prediction",
                   page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────── Theme: magenta ───────────────────────────────
INK, MAG, MAG2, MAG3 = "#2A0F1F", "#B0136B", "#D63A8E", "#F7D3E6"
PLUM, GOLD, RED, GREY, PINK = "#6B2D5C", "#E8A33D", "#E0662B", "#8C7A84", "#F08CB8"
PURPLE, PURPLE2, TEAL = MAG, MAG2, PLUM     # names kept for the chart code below
PALETTE = [MAG, PLUM, GOLD, PINK, GREY, RED, "#C9A0B8", "#5A4450"]
MODEL_COLOURS = {"Gradient Boosting": MAG, "Random Forest": PLUM, "KNN": GOLD, "Decision Tree": PINK,
                 "Logistic Regression": GREY}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@500;600&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: 'IBM Plex Sans', sans-serif; color:{INK}; }}
.block-container {{ padding-top: 3.4rem; max-width: 1240px; }}
.report-head {{ border-left: 8px solid {MAG}; padding: .2rem 0 .2rem 1.2rem; margin-bottom: 1.1rem; }}
.report-head .case {{ font-family:'IBM Plex Mono', monospace; font-size:.8rem; letter-spacing:.12em; color:{MAG};
  text-transform:uppercase; }}
.report-head h1 {{ font-family:'Space Grotesk', sans-serif; font-weight:700; font-size:2.15rem; color:{INK};
  margin:.2rem 0 .3rem; line-height:1.15; }}
.report-head p {{ margin:0; color:#5A4450; max-width:900px; }}
.strip {{ display:flex; flex-wrap:wrap; border-top:2px solid {INK}; border-bottom:2px solid {INK}; margin:.4rem 0 1.4rem; }}
.strip > div {{ flex:1 1 170px; padding:.75rem 1rem; border-right:1px dashed #D9BFCD; }}
.strip > div:last-child {{ border-right:none; }}
.strip .v {{ font-family:'IBM Plex Mono', monospace; font-size:1.55rem; font-weight:600; color:{INK}; }}
.strip .v.bad {{ color:{RED}; }} .strip .v.good {{ color:{MAG}; }}
.strip .l {{ font-size:.78rem; color:#5A4450; }}
.chapter {{ font-family:'IBM Plex Mono', monospace; color:{MAG}; font-size:.85rem; letter-spacing:.1em;
  text-transform:uppercase; margin-top:.4rem; }}
.chapter-title {{ font-family:'Space Grotesk', sans-serif; font-size:1.75rem; font-weight:700; color:{INK};
  margin:0 0 .6rem; }}
.kpi {{ background:#fff; border:1px solid #EBD5E1; border-left:5px solid {MAG}; border-radius:4px;
  padding:.8rem 1rem; height:100%; }}
.kpi .v {{ font-family:'IBM Plex Mono', monospace; font-size:1.55rem; font-weight:600; color:{INK}; }}
.kpi .l {{ font-size:.76rem; color:#5A4450; text-transform:uppercase; letter-spacing:.05em; font-weight:600; }}
.kpi .s {{ font-size:.78rem; color:{GREY}; }}
.kpi.teal {{ border-left-color:{PLUM}; }} .kpi.gold {{ border-left-color:{GOLD}; }} .kpi.red {{ border-left-color:{RED}; }}
.section {{ font-family:'Space Grotesk', sans-serif; font-size:1.25rem; font-weight:700; color:{INK};
  margin:1.4rem 0 .45rem; }}
.note {{ background:#FDF2F8; border:1px solid #F3D5E6; padding:.8rem 1rem; border-radius:4px; font-size:.92rem;
  color:{INK}; }}
.warn {{ background:#FFF6EA; border:1px solid #F5DDB8; padding:.8rem 1rem; border-radius:4px; font-size:.92rem;
  color:{INK}; }}
.rq {{ background:#fff; border:2px solid {INK}; border-radius:4px; padding:1rem 1.25rem;
  box-shadow: 6px 6px 0 {MAG3}; }}
.rq-main {{ font-size:1.06rem; font-weight:600; line-height:1.6; color:{INK}; }}
.logos {{ margin:.2rem 0 .3rem; font-family:'IBM Plex Mono', monospace; font-size:.8rem; color:#5A4450; }}
.logos span {{ display:inline-block; border:1px solid #D9BFCD; border-radius:3px; padding:.15rem .5rem;
  margin:2px 5px 2px 0; background:#fff; }}
[data-testid="stSidebar"] {{ background:#FDF2F8; border-right:1px solid #F3D5E6; }}
[data-testid="stSidebar"] .side-title {{ font-family:'Space Grotesk', sans-serif; font-size:1.25rem; font-weight:700;
  color:{INK}; line-height:1.2; }}
[data-testid="stSidebar"] .side-sub {{ font-family:'IBM Plex Mono', monospace; font-size:.72rem; color:{MAG};
  letter-spacing:.1em; text-transform:uppercase; }}
[data-testid="stSidebar"] div[role="radiogroup"] label {{ padding:.35rem .5rem; border-radius:4px; width:100%;
  margin-bottom:.1rem; }}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{ background:#fff;
  box-shadow: inset 4px 0 0 {MAG}; font-weight:700; }}
.side-links a {{ color:{MAG}; text-decoration:none; font-weight:600; }}
.side-links a span {{ text-decoration:underline; }}
.foot {{ font-family:'IBM Plex Mono', monospace; font-size:.75rem; color:{GREY}; border-top:1px dashed #D9BFCD;
  margin-top:2rem; padding-top:.6rem; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, value, label, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK),
                      title_font=dict(size=15, color=INK, family="Space Grotesk, sans-serif"), legend_title_text="")
    return fig


CAT = ["Gender", "Education_Level", "Course_Name", "Engagement_Level", "Learning_Style"]
NUM = ["Age", "Time_Spent_on_Videos", "Quiz_Attempts", "Quiz_Scores", "Forum_Participation",
       "Assignment_Completion_Rate", "Final_Exam_Score", "Feedback_Score"]
NICE = {c: c.replace("_", " ") for c in CAT + NUM}
MODELS = {"Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
          "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
          "KNN": lambda: KNeighborsClassifier(),
          "Decision Tree": lambda: DecisionTreeClassifier(random_state=42),
          "Logistic Regression": lambda: LogisticRegression(max_iter=1000)}


@st.cache_data(show_spinner=False)
def load():
    d = pd.read_csv(ROOT / "personalized_learning_dataset.csv")
    d["Dropout"] = (d["Dropout_Likelihood"] == "Yes").astype(int)
    return d


def preprocessor():
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])


def metrics(y, p):
    yp = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(Accuracy=accuracy_score(y, yp), Precision=precision_score(y, yp, zero_division=0),
                Recall=recall_score(y, yp), F1=f1_score(y, yp), AUC=roc_auc_score(y, p),
                fpr=fpr, tpr=tpr, cm=confusion_matrix(y, yp))


@st.cache_resource(show_spinner="Training five models with a correct pipeline…")
def correct_pipeline(d):
    X, y = d[CAT + NUM], d["Dropout"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    out = {}
    for name, mk in MODELS.items():
        pipe = ImbPipeline([("pre", preprocessor()), ("smote", SMOTE(random_state=42)), ("model", mk())])
        pipe.fit(Xtr, ytr)
        out[name] = metrics(yte.values, pipe.predict_proba(Xte)[:, 1])
    return out, yte


@st.cache_resource(show_spinner="Running the leaky pipeline (SMOTE before the split)…")
def leaky_pipeline(d, shuffle_labels=False):
    Xe = preprocessor().fit_transform(d[CAT + NUM])
    y = d["Dropout"].values
    if shuffle_labels:
        y = np.random.default_rng(0).permutation(y)
    Xs, ys = SMOTE(random_state=42).fit_resample(Xe, y)
    synthetic = np.r_[np.zeros(len(y)), np.ones(len(ys) - len(y))].astype(bool)
    idx = np.arange(len(ys))
    itr, ite = train_test_split(idx, test_size=0.2, random_state=42)
    out = {}
    for name, mk in MODELS.items():
        m = mk().fit(Xs[itr], ys[itr])
        p = m.predict_proba(Xs[ite])[:, 1]
        res = metrics(ys[ite], p)
        real = ~synthetic[ite]
        res["AUC real rows"] = roc_auc_score(ys[ite][real], p[real])
        res["Recall real dropouts"] = ((p[real & (ys[ite] == 1)] >= .5).mean())
        res["Recall synthetic rows"] = ((p[synthetic[ite]] >= .5).mean())
        res["test_size"] = len(ite)
        res["synthetic_share"] = synthetic[ite].mean()
        out[name] = res
    return out


df = load()
DROP = df["Dropout"].mean()
good, y_test = correct_pipeline(df)
leaky = leaky_pipeline(df)
best_good_auc = max(v["AUC"] for v in good.values())

def ch_overview():
    LOGOS = ["🐍 Python", "⚡ Apache PySpark", "🔬 scikit-learn", "⚖️ imbalanced-learn", "📊 Plotly", "📈 Tableau",
             "🎈 Streamlit"]
    st.markdown('<div class="logos">Tools: ' + "".join(f"<span>{t}</span>" for t in LOGOS) + "</div>",
                unsafe_allow_html=True)
    st.markdown('<div class="section">Research question</div>', unsafe_allow_html=True)
    st.markdown('<div class="rq"><div class="rq-main">Can online-learning behaviour (video time, quiz activity, '
                'forum participation, assignment completion, engagement level and learning style) be used to '
                'predict which students are likely to drop out, and does a careful, leakage-free evaluation '
                'support the original high accuracy?</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section">Original big-data pipeline (Apache PySpark)</div>', unsafe_allow_html=True)
    st.markdown('<div class="note">The project was originally built as a <b>big-data pipeline in Apache PySpark</b>: '
                'Java, Hadoop and the Spark shell were installed and configured; the data was loaded into Spark '
                'DataFrames; preprocessing (missing values, categorical encoding, feature scaling) and SMOTE '
                'balancing were applied; and Gradient Boosting, Random Forest, Decision Tree and Logistic '
                'Regression were trained with <b>Spark MLlib</b> (KNN with scikit-learn), alongside K-Means '
                'clustering with PCA. Results were explored in <b>Tableau</b>. This app reproduces the same steps with '
                'scikit-learn so it can run in a browser without a Spark cluster.</div>', unsafe_allow_html=True)
    l, r = st.columns([1.15, 1])
    with l:
        st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
        st.markdown(f"""
- **The original 87% accuracy came from data leakage.** SMOTE was applied before the train/test split, so the
  test set contained synthetic copies of training students. Repeating that mistake reproduces the reported
  numbers almost exactly (accuracy **{leaky['Gradient Boosting']['Accuracy']:.1%}**, AUC
  **{leaky['Gradient Boosting']['AUC']:.2f}**).
- **Done correctly, no model predicts dropout.** With SMOTE applied only to training data, every model scores an
  AUC between **{min(v['AUC'] for v in good.values()):.2f} and {best_good_auc:.2f}**, the level of a coin toss.
- **The label-shuffle test confirms it.** With dropout labels randomly shuffled, the leaky pipeline still scores
  AUC **{leaky_pipeline(df, True)['Gradient Boosting']['AUC']:.2f}**. The high score measures leakage, not learning.
- **The leaky model recognises synthetic students, not dropouts.** It flags
  **{leaky['Gradient Boosting']['Recall synthetic rows']:.0%}** of SMOTE-generated rows but
  **{leaky['Gradient Boosting']['Recall real dropouts']:.0%}** of real dropouts.
- **The dataset shows no real relationships.** Engagement, scores and activity are unrelated to each other and to
  dropout (largest correlation 0.03; dropout is about 20% in every group), which suggests it was randomly
  generated.
""")
    with r:
        st.markdown('<div class="section">The same models, two pipelines</div>', unsafe_allow_html=True)
        comp = pd.DataFrame([{"Model": n, "Pipeline": "Leaky (SMOTE before split)", "AUC": leaky[n]["AUC"]}
                             for n in MODELS] +
                            [{"Model": n, "Pipeline": "Correct (SMOTE in training only)", "AUC": good[n]["AUC"]}
                             for n in MODELS])
        fig = px.bar(comp, x="AUC", y="Model", color="Pipeline", barmode="group", orientation="h",
                     color_discrete_map={"Leaky (SMOTE before split)": RED,
                                         "Correct (SMOTE in training only)": TEAL},
                     text=comp.AUC.map(lambda v: f"{v:.2f}"))
        fig.add_vline(x=0.5, line_dash="dash", line_color=GREY, annotation_text="coin toss")
        fig.update_xaxes(range=[0, 1.05])
        fig.update_layout(legend=dict(orientation="h", y=-0.2), yaxis_title="")
        st.plotly_chart(style(fig, 420), width="stretch")



def ch_explore():
    st.markdown('<div class="section">🔎 Who are the learners?</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    feat = a.selectbox("Numeric feature", NUM, index=6, format_func=lambda x: NICE[x])
    grp = b.selectbox("Compare across", CAT + ["Dropout_Likelihood"], index=3,
                      format_func=lambda x: NICE.get(x, "Dropout likelihood"))
    l, r = st.columns(2)
    fig = px.histogram(df, x=feat, color=grp, barmode="overlay", opacity=.6, nbins=30,
                       color_discrete_sequence=PALETTE, title=f"Distribution of {NICE[feat].lower()}")
    l.plotly_chart(style(fig, 380), width="stretch")
    fig = px.box(df, x=grp, y=feat, color=grp, color_discrete_sequence=PALETTE,
                 title=f"{NICE[feat]} by {NICE.get(grp, 'dropout likelihood').lower()}")
    r.plotly_chart(style(fig, 380).update_layout(showlegend=False), width="stretch")

    st.markdown('<div class="section">Does anything relate to dropout?</div>', unsafe_allow_html=True)
    rows = []
    for col in CAT:
        chi, p, _, _ = chi2_contingency(pd.crosstab(df[col], df["Dropout"]))
        rates = df.groupby(col)["Dropout"].mean()
        rows.append({"Feature": NICE[col], "Lowest dropout rate": f"{rates.min():.1%}",
                     "Highest dropout rate": f"{rates.max():.1%}", "p-value (chi-square)": round(p, 3),
                     "Significant?": "Yes" if p < .05 else "No"})
    l, r = st.columns([1.2, 1])
    l.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    eng = df.groupby("Engagement_Level")["Dropout"].mean().reindex(["Low", "Medium", "High"]).reset_index()
    fig = px.bar(eng, x="Engagement_Level", y="Dropout", text=eng.Dropout.map(lambda v: f"{v:.1%}"),
                 color="Engagement_Level", color_discrete_sequence=[RED, GOLD, TEAL],
                 title="Dropout rate by engagement level")
    fig.update_yaxes(tickformat=".0%", range=[0, .3])
    r.plotly_chart(style(fig, 330).update_layout(showlegend=False, xaxis_title=""), width="stretch")

    st.markdown('<div class="section">Correlations between all numeric features and dropout</div>',
                unsafe_allow_html=True)
    corr = df[NUM + ["Dropout"]].corr().round(3)
    corr.index = corr.columns = [NICE.get(c_, c_) for c_ in corr.columns]
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                    title="Every value off the diagonal is close to zero")
    st.plotly_chart(style(fig, 520), width="stretch")
    st.markdown('<div class="note">In real education data, quiz scores, assignment completion and exam scores are '
                'usually strongly related, and engagement predicts outcomes. Here, nothing is related to anything, '
                'a sign of a randomly generated practice dataset. That is why no model can find a pattern.</div>',
                unsafe_allow_html=True)



def ch_models():
    st.markdown('<div class="section">🤖 The correct pipeline: SMOTE applied to training data only</div>',
                unsafe_allow_html=True)
    st.caption(f"80/20 stratified split (random_state 42) · {len(y_test):,} real students in the test set · "
               "encoding, scaling and SMOTE fitted inside the training pipeline")
    tbl = pd.DataFrame([{"Model": n, **{k: v for k, v in good[n].items() if k in
                                         ["Accuracy", "Precision", "Recall", "F1", "AUC"]}} for n in MODELS])
    l, r = st.columns([1.1, 1])
    l.dataframe(tbl.style.format({c_: "{:.3f}" for c_ in tbl.columns if c_ != "Model"}), width="stretch",
                hide_index=True)
    base = 1 - y_test.mean()
    l.markdown(f'<div class="warn">Always compare with the <b>majority-class baseline</b>: predicting "no dropout" '
               f'for everyone already scores <b>{base:.1%}</b> accuracy. Gradient Boosting\'s accuracy looks fine '
               f'only because it predicts almost no dropouts at all (recall {good["Gradient Boosting"]["Recall"]:.0%}).'
               f'</div>', unsafe_allow_html=True)
    fig = go.Figure()
    for n in MODELS:
        fig.add_trace(go.Scatter(x=good[n]["fpr"], y=good[n]["tpr"], name=f"{n} (AUC {good[n]['AUC']:.2f})",
                                 line=dict(color=MODEL_COLOURS[n], width=2.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GREY), showlegend=False))
    fig.update_layout(title="ROC curves: all hug the diagonal (no predictive power)",
                      xaxis_title="False positive rate", yaxis_title="True positive rate", legend=dict(x=.45, y=.05))
    r.plotly_chart(style(fig, 420), width="stretch")
    mname = st.selectbox("Confusion matrix for", list(MODELS))
    cm = good[mname]["cm"]
    fig = px.imshow(cm, text_auto=True, x=["Pred: stays", "Pred: drops out"], y=["True: stays", "True: drops out"],
                    color_continuous_scale=[[0, "#FDF2F8"], [1, PURPLE]], title=f"{mname} on real test students")
    st.plotly_chart(style(fig, 360).update_coloraxes(showscale=False), width="stretch")



def ch_leak():
    st.markdown('<div class="section">🧪 How SMOTE before the split inflates results</div>', unsafe_allow_html=True)
    st.markdown('<div class="note"><b>SMOTE</b> creates new "synthetic" minority-class rows by blending each real '
                'dropout with its nearest neighbours. If this happens <b>before</b> the data is split, near-copies '
                'of the same student end up in both the training set and the test set, and the test stops being a '
                'fair exam. It also makes synthetic rows easy to spot, because they sit between real points.</div>',
                unsafe_allow_html=True)
    st.markdown("")
    l, r = st.columns(2)
    with l:
        st.markdown("**❌ Leaky order**")
        st.code("encode + scale (all data)\n→ SMOTE (all data)\n→ train/test split\n→ train → test", language="text")
    with r:
        st.markdown("**✅ Correct order**")
        st.code("train/test split\n→ encode + scale (fit on train)\n→ SMOTE (train only)\n→ train → test on "
                "real, untouched students", language="text")
    shuffle = st.toggle("Shuffle the dropout labels randomly (the label-shuffle test)", value=False,
                        help="If a pipeline still scores highly on random labels, its score cannot come from "
                             "real patterns.")
    lk = leaky_pipeline(df, shuffle)
    m_sel = st.radio("Model", list(MODELS), horizontal=True)
    res = lk[m_sel]
    k = st.columns(4)
    kpi(k[0], f"{res['AUC']:.2f}", "Leaky AUC", f"test set: {res['synthetic_share']:.0%} synthetic rows", "red")
    kpi(k[1], f"{res['AUC real rows']:.2f}", "AUC on real students only", "same model, same test set", "teal")
    kpi(k[2], f"{res['Recall synthetic rows']:.0%}", "Synthetic rows flagged", "what the model really learned",
        "gold")
    kpi(k[3], f"{res['Recall real dropouts']:.0%}", "Real dropouts caught", "what we actually care about")
    rows = []
    for n in MODELS:
        rows += [{"Model": n, "Evaluation": "Leaky test set (with synthetic rows)", "AUC": lk[n]["AUC"]},
                 {"Model": n, "Evaluation": "Real students in the leaky test set", "AUC": lk[n]["AUC real rows"]},
                 {"Model": n, "Evaluation": "Correct pipeline (real labels)", "AUC": good[n]["AUC"]}]
    fig = px.bar(pd.DataFrame(rows), x="Model", y="AUC", color="Evaluation", barmode="group",
                 color_discrete_map={"Leaky test set (with synthetic rows)": RED,
                                     "Real students in the leaky test set": GOLD,
                                     "Correct pipeline (real labels)": TEAL},
                 title=("Random labels: " if shuffle else "") + "Only the correct pipeline gives an honest score")
    fig.add_hline(y=0.5, line_dash="dash", line_color=GREY, annotation_text="coin toss")
    fig.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style(fig, 420).update_layout(legend=dict(orientation="h", y=-0.2), xaxis_title=""),
                    width="stretch")
    st.markdown('<div class="note">Why do Random Forest and KNN still score well on <b>real</b> students in the leaky '
                'test set? Because SMOTE built synthetic copies <i>from those same students</i>, and the copies went '
                'into training. Flexible models that memorise neighbours (KNN, Random Forest) then recognise the test '
                'students. Leakage is not only about synthetic rows in the test set; it is any information from the '
                'test set reaching training. Only the correct pipeline (dark plum bars) avoids both.</div>',
                unsafe_allow_html=True)
    if shuffle:
        st.markdown('<div class="warn">With completely random labels there is nothing to learn, yet the leaky '
                    'pipeline still reports a high AUC. This proves the original score came from the pipeline, not '
                    'from student behaviour.</div>', unsafe_allow_html=True)



def ch_cluster():
    st.markdown('<div class="section">🧩 Are there natural groups of learners?</div>', unsafe_allow_html=True)

    @st.cache_data(show_spinner="Clustering…")
    def clustering(k):
        Xn = StandardScaler().fit_transform(df[NUM])
        km = KMeans(k, n_init=10, random_state=42).fit(Xn)
        pcs = PCA(2, random_state=42).fit(Xn)
        P = pcs.transform(Xn)
        s_full = silhouette_score(Xn, km.labels_, sample_size=3000, random_state=0)
        km2 = KMeans(k, n_init=10, random_state=42).fit(P)
        s_pca = silhouette_score(P, km2.labels_, sample_size=3000, random_state=0)
        return km.labels_, P, s_full, s_pca, pcs.explained_variance_ratio_

    k_ = st.slider("Number of clusters (k)", 2, 6, 3)
    labels, P, s_full, s_pca, evr = clustering(k_)
    k = st.columns(3)
    kpi(k[0], f"{s_full:.2f}", "Silhouette, all features", "1 = perfect groups, 0 = no structure", "red")
    kpi(k[1], f"{s_pca:.2f}", "Silhouette, 2-D PCA only", "clustering the flattened picture", "gold")
    kpi(k[2], f"{evr.sum():.0%}", "Variance kept by 2 PCs", "of the 8 numeric features", "teal")
    pdf = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1], "Cluster": labels.astype(str),
                        "Learning style": df["Learning_Style"], "Engagement": df["Engagement_Level"]})
    fig = px.scatter(pdf.sample(3000, random_state=1), x="PC1", y="PC2", color="Cluster", opacity=.6,
                     hover_data=["Learning style", "Engagement"], color_discrete_sequence=PALETTE,
                     title=f"K-Means (k={k_}) shown on the first two principal components")
    st.plotly_chart(style(fig, 460), width="stretch")
    prof = df[NUM].assign(Cluster=labels.astype(str)).groupby("Cluster").mean().round(1)
    prof.columns = [NICE[c_] for c_ in prof.columns]
    st.dataframe(prof, width="stretch")
    st.markdown(f'<div class="note">On the real features the silhouette is only about <b>{s_full:.2f}</b>: the '
                f'points form one even cloud and K-Means simply slices it. A higher score appears only when the data '
                f'is first squashed to two dimensions (about {s_pca:.2f}), which is a property of the projection, '
                f'not of the learners. The clusters also do not line up with learning styles.</div>',
                unsafe_allow_html=True)



def ch_reported():
    st.markdown('<div class="section">📋 Original report (Table 2) vs this reproduction</div>', unsafe_allow_html=True)
    rep = pd.DataFrame({"Model": ["Gradient Boosting", "Random Forest", "KNN", "Decision Tree", "Logistic Regression"],
                        "Reported accuracy": [0.8745, 0.8428, 0.8391, 0.7999, 0.5106],
                        "Reported AUC": [0.8812, 0.8662, 0.9860, 0.8285, 0.5101]})
    rep["Leaky reproduction accuracy"] = rep.Model.map(lambda n: leaky[n]["Accuracy"])
    rep["Leaky reproduction AUC"] = rep.Model.map(lambda n: leaky[n]["AUC"])
    rep["Correct pipeline AUC"] = rep.Model.map(lambda n: good[n]["AUC"])
    st.dataframe(rep.style.format({c_: "{:.3f}" for c_ in rep.columns if c_ != "Model"}), width="stretch",
                 hide_index=True)
    long_ = rep.melt(id_vars="Model", value_vars=["Reported AUC", "Leaky reproduction AUC", "Correct pipeline AUC"],
                     var_name="Source", value_name="AUC")
    fig = px.bar(long_, x="Model", y="AUC", color="Source", barmode="group",
                 color_discrete_map={"Reported AUC": GREY, "Leaky reproduction AUC": RED, "Correct pipeline AUC": TEAL},
                 title="The leaky reproduction matches the report; the correct pipeline does not")
    fig.add_hline(y=0.5, line_dash="dash", line_color=GREY)
    st.plotly_chart(style(fig, 420).update_layout(xaxis_title="", legend=dict(orientation="h", y=-0.2)),
                    width="stretch")
    st.markdown("""
**Other points noticed in the original report**
- **Precision and recall appear swapped** for Gradient Boosting: its confusion matrix (TP 1,203, FP 17, FN 375)
  gives precision 0.99 and recall 0.76, the reverse of the table.
- **The KNN confusion matrix adds up to 16,086 rows**, the whole SMOTE-balanced dataset rather than a 20% test set.
- **The cluster silhouette of 0.50** does not hold on the full feature space (about 0.1).
- **"Lower engagement raises dropout"** is not supported: dropout is about 18% to 20% at every engagement level.

Logistic Regression's reported score (AUC 0.51) was the honest one: it is the model least able to memorise
synthetic rows.
""")



def ch_lessons():
    st.markdown('<div class="section">📚 Lessons for trustworthy education analytics</div>', unsafe_allow_html=True)
    st.markdown("""
1. **Split first, then resample.** SMOTE, scaling and encoding must be fitted on training data only. Using an
   `imblearn` pipeline makes this automatic.
2. **Test on real people only.** Synthetic rows must never appear in a test set.
3. **Always report a baseline.** With 80% non-dropouts, 80% accuracy is free.
4. **Use the label-shuffle test.** If a model still scores well on random labels, the evaluation is broken.
5. **Look at the data before modelling.** A correlation heatmap that is completely flat is a warning sign.
6. **Check that numbers agree.** Confusion matrices, precision and recall must be consistent with each other.
""")
    st.markdown('<div class="section">Methods</div>', unsafe_allow_html=True)
    st.markdown("""
- **Data:** personalised learning dataset with 10,000 students and 15 columns (demographics, course, video time,
  quizzes, forum activity, assignment completion, engagement level, exam score, learning style, feedback, dropout
  likelihood).
- **Original project:** built with **Apache PySpark** (Spark MLlib) in Jupyter, after installing and configuring
  Java, Hadoop and the Spark shell; KNN used scikit-learn; findings were visualised in Tableau dashboards.
- **This app:** scikit-learn and imbalanced-learn implement the same algorithms, so the analysis is reproducible
  in a browser without a Spark cluster. The PySpark code can be re-run with the corrected order (split first,
  then SMOTE on training data only).
- **Models:** Gradient Boosting, Random Forest, KNN, Decision Tree and Logistic Regression; 80/20 stratified split,
  random_state 42.
- **Clustering:** K-Means on standardised numeric features, visualised with PCA; silhouette on both spaces.
""")
    st.markdown('<div class="note">For a project with genuine predictive signal, see the companion <b>Student '
                'Outcomes Prediction</b> app, built on real, openly published university data.</div>',
                unsafe_allow_html=True)
    st.download_button("⬇️ Download the dataset (CSV)", df.drop(columns=["Dropout"]).to_csv(index=False).encode(),
                       "personalized_learning_dataset.csv", "text/csv")



# ─────────────────────────────── Chapters (sidebar navigation) ───────────────────────────────
CHAPTERS = [("Overview", "📌", ch_overview), ("Data explorer", "🔎", ch_explore), ("Model lab", "🤖", ch_models),
            ("Leakage lab", "🧪", ch_leak), ("Clustering", "🧩", ch_cluster),
            ("Reported vs reproduced", "📋", ch_reported), ("Lessons and methods", "📚", ch_lessons)]
LABELS = [f"{i:02d}  {ic} {n}" for i, (n, ic, _) in enumerate(CHAPTERS, 1)]
if "chapter" not in st.session_state:
    st.session_state["chapter"] = LABELS[0]

with st.sidebar:
    st.markdown('<div class="side-sub">Case file · learning analytics</div>'
                '<div class="side-title">Can we predict student dropout?</div>', unsafe_allow_html=True)
    st.markdown("**Anuja Gaikwad**  \nMSc Data Science, Distinction  \nCoventry University")
    st.markdown("---")
    st.radio("Chapters", LABELS, key="chapter", label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Dataset: {len(df):,} online learners, {len(CAT) + len(NUM)} features, "
               f"{DROP:.1%} labelled as likely dropouts.")
    st.caption("Original pipeline: Apache PySpark (Spark MLlib) on Java, Hadoop and Spark, with Tableau dashboards.")
    st.markdown('<div class="side-links">📂&nbsp;<a href="https://github.com/anujag14/Personalised_learning_analysis">'
                '<span>GitHub repo</span></a><br>🔗&nbsp;<a href="https://www.linkedin.com/in/anujagaikwad">'
                '<span>LinkedIn</span></a></div>', unsafe_allow_html=True)

# ─────────────────────────────── Report header ───────────────────────────────
st.markdown("""
<div class="report-head">
  <div class="case">Investigation · Personalised learning dataset · Apache PySpark project, re-analysed</div>
  <h1>🎓 Personalised Learning Analytics: Can We Predict Student Dropout?</h1>
  <p>A big-data learning-analytics project originally built with <b>Apache PySpark</b>, re-examined step by step.
  It explores 10,000 online learners, rebuilds the dropout models with a correct pipeline, and shows how a
  common data-leakage mistake can turn a coin-toss model into an apparently excellent one.</p>
</div>
""", unsafe_allow_html=True)
shuf = leaky_pipeline(df, True)['Gradient Boosting']['AUC']
st.markdown(f"""
<div class="strip">
  <div><div class="v">{len(df):,}</div><div class="l">students, {DROP:.1%} labelled dropout</div></div>
  <div><div class="v bad">{leaky['Gradient Boosting']['AUC']:.2f}</div><div class="l">AUC with leakage (SMOTE before the split)</div></div>
  <div><div class="v good">{best_good_auc:.2f}</div><div class="l">AUC done correctly (SMOTE in training only)</div></div>
  <div><div class="v bad">{shuf:.2f}</div><div class="l">leaky AUC on random labels</div></div>
  <div><div class="v">0.03</div><div class="l">strongest correlation between any two features</div></div>
</div>
""", unsafe_allow_html=True)

i = LABELS.index(st.session_state["chapter"])
name, icon, fn = CHAPTERS[i]
st.markdown(f'<div class="chapter">Chapter {i + 1:02d} of {len(CHAPTERS):02d}</div>'
            f'<div class="chapter-title">{icon} {name}</div>', unsafe_allow_html=True)
fn()


def go_to(j):
    st.session_state["chapter"] = LABELS[j]


st.markdown("")
p, _, n = st.columns([1, 2, 1])
if i > 0:
    p.button(f"← {CHAPTERS[i - 1][0]}", on_click=go_to, args=(i - 1,), width="stretch")
if i < len(CHAPTERS) - 1:
    n.button(f"{CHAPTERS[i + 1][0]} →", on_click=go_to, args=(i + 1,), width="stretch", type="primary")

st.markdown('<div class="foot">Built with Streamlit · Anuja Gaikwad · MSc Data Science, Coventry University · '
            'original pipeline in Apache PySpark</div>', unsafe_allow_html=True)

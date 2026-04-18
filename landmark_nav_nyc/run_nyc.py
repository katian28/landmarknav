"""
NYC Proof-of-Concept Pipeline
==============================
Landmark Nav — Real-Data Validation
Katia Gwaneza Nkurunziza · Minerva University · 2026

Corridor: Broadway, 14th St (Union Square) → 34th St (Herald Square)
4 decision nodes · 20 POIs · Real Google Maps review counts

Purpose:
    This is NOT a claim that the Kigali model applies to New York.
    It is a proof-of-concept showing the pipeline produces
    interpretable results when fed real review data — confirming
    the methodology is technically sound.

    The Kigali model failed to use real data because many landmarks
    do not have Google Maps listings. NYC is used purely as a
    data-rich validation environment.

Run:
    python run_nyc.py
"""

import os, math, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# ── Weights (same as Kigali model — intentionally unchanged) ──────────────────
W1, W2, W3 = 0.40, 0.35, 0.25

def zscore(s):
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0

def ols_fit(X, y):
    n = len(y)
    Xm = np.column_stack([np.ones(n), X])
    beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    yhat = Xm @ beta
    res = y - yhat
    ss_res = np.sum(res**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot
    return {"beta": beta, "yhat": yhat, "res": res, "ss_res": ss_res, "r2": r2, "n": n}

def aic(ss_res, n, k=2):
    s2 = ss_res / n
    ll = -n/2 * (np.log(2*np.pi*s2) + 1)
    return 2*k - 2*ll

def se_t_p(X, y, beta, ss_res):
    n = len(y)
    Xm = np.column_stack([np.ones(n), X])
    s2 = ss_res / (n - 2)
    var = s2 * np.linalg.inv(Xm.T @ Xm).diagonal()
    se = np.sqrt(var)
    t = beta / se
    from scipy.stats import t as tdist
    p = [2*(1 - tdist.cdf(abs(ti), df=n-2)) for ti in t]
    return se, t, p

def cv_rmse(X, y, k=5, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(y))
    folds = np.array_split(idx, k)
    rmses = []
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        r = ols_fit(X[train], y[train])
        yp = r["beta"][0] + r["beta"][1]*X[test]
        rmses.append(np.sqrt(np.mean((y[test]-yp)**2)))
    return np.mean(rmses), np.std(rmses)

def haversine_m(la1,lo1,la2,lo2):
    R=6371000
    f1,f2=math.radians(la1),math.radians(la2)
    a=math.sin(math.radians(la2-la1)/2)**2+math.cos(f1)*math.cos(f2)*math.sin(math.radians(lo2-lo1)/2)**2
    return R*2*math.atan2(math.sqrt(a),math.sqrt(1-a))

# ── Load & score ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  LANDMARK NAV — NYC PROOF-OF-CONCEPT")
print("  Broadway corridor · Union Square → Herald Square")
print("=" * 60)

df = pd.read_csv("data/nyc_pois.csv")
n_verify = (df["verified"] == "VERIFY").sum()
n_est    = (df["verified"] == "estimated").sum()
n_conf   = (df["verified"] == "confirmed").sum()
print(f"\n  {len(df)} POIs · {df['node_id'].nunique()} nodes")
print(f"  Review counts: {n_conf} confirmed · {n_verify} to verify · {n_est} estimated")
print(f"  ⚠  Estimated counts should be verified on Google Maps before submission\n")

df["log_review"]      = np.log1p(df["google_review_count"])
df["physical_size_z"] = zscore(np.log1p(df["physical_size_m2"]))
df["visual_z"]        = zscore(df["visual_score_raw"])
df["functional_z"]    = zscore(df["functional_ut_raw"])
df["baseline_score_z"]= df["physical_size_z"]
sal = W1*df["visual_z"] + W2*df["cultural_ind"] + W3*df["functional_z"]
df["salience_score_z"]= zscore(sal)

df["baseline_rank"] = df.groupby("node_id")["baseline_score_z"].rank(ascending=False,method="first").astype(int)
df["salience_rank"]  = df.groupby("node_id")["salience_score_z"].rank(ascending=False,method="first").astype(int)

# ── Sensitivity analysis ─────────────────────────────────────────────────────
sens_rows = []
for param, delta in [("w1",0.10),("w1",-0.10),("w2",0.10),("w2",-0.10),("w3",0.10),("w3",-0.10)]:
    w = {"w1":W1,"w2":W2,"w3":W3}; w[param]+=delta
    t=sum(w.values()); w={k:v/t for k,v in w.items()}
    ps = zscore(w["w1"]*df["visual_z"]+w["w2"]*df["cultural_ind"]+w["w3"]*df["functional_z"])
    rho,_ = spearmanr(df["salience_score_z"], ps)
    sens_rows.append({"perturbation":f"{param} {'+' if delta>0 else ''}{int(delta*100)}%","rho":round(rho,4),"stable":rho>=0.90})
sens_df = pd.DataFrame(sens_rows)
print("  Sensitivity analysis (±10% weight perturbations):")
for _,r in sens_df.iterrows():
    print(f"    {r['perturbation']:18s}  ρ={r['rho']:.4f}  {'✓' if r['stable'] else '✗'}")
print(f"  Model stability: {'✓ ALL STABLE' if sens_df['stable'].all() else '✗ UNSTABLE'}\n")

# ── RQ1: Regression ───────────────────────────────────────────────────────────
y  = df["log_review"].values
Xa = df["baseline_score_z"].values
Xb = df["salience_score_z"].values

ra = ols_fit(Xa, y); rb = ols_fit(Xb, y)
sea,ta,pa = se_t_p(Xa,y,ra["beta"],ra["ss_res"])
seb,tb,pb = se_t_p(Xb,y,rb["beta"],rb["ss_res"])
aica = aic(ra["ss_res"],len(y)); aicb = aic(rb["ss_res"],len(y))
rmse_a,rsd_a = cv_rmse(Xa,y); rmse_b,rsd_b = cv_rmse(Xb,y)

dr2   = rb["r2"]-ra["r2"]
daic  = aica-aicb
drmse = rmse_a-rmse_b
c1 = dr2>=0.10; c2 = daic>2; c3 = pb[1]<0.05
success_rq1 = c1 or c2 or c3

SEP = "─"*60
print(f"{'RQ1: REGRESSION':^60}")
print(SEP)
print(f"  Model A (Baseline)  R²={ra['r2']:.4f}  AIC={aica:.1f}  CV-RMSE={rmse_a:.4f}")
print(f"    β={ra['beta'][1]:.4f}  SE={sea[1]:.4f}  t={ta[1]:.3f}  p={pa[1]:.4f}")
print(f"  Model B (Salience)  R²={rb['r2']:.4f}  AIC={aicb:.1f}  CV-RMSE={rmse_b:.4f}")
print(f"    β={rb['beta'][1]:.4f}  SE={seb[1]:.4f}  t={tb[1]:.3f}  p={pb[1]:.4f}")
print(f"  ΔR²={dr2:+.4f} ({'✓' if c1 else '✗'})  ΔAIC={daic:+.1f} ({'✓' if c2 else '✗'})  p={'✓' if c3 else '✗'}")
print(f"  ΔRMSE={drmse:+.4f}  OUTCOME: {'✓ SUCCESS' if success_rq1 else '✗ not met'}\n")

# ── RQ2: Distinctiveness ──────────────────────────────────────────────────────
cat_counts = df["category"].value_counts()
df["distinctiveness"] = df["category"].map(lambda c: 1.0/cat_counts[c])

nodes_df  = df.groupby("node_id").first().reset_index()[["node_id"]]
node_res  = []
for nid in df["node_id"].unique():
    nd = df[df["node_id"]==nid]
    tb = nd.loc[nd["baseline_rank"].idxmin()]
    ts = nd.loc[nd["salience_rank"].idxmin()]
    node_res.append({
        "node_id":nid,
        "baseline_top":tb["name"],"baseline_cat":tb["category"],"baseline_d":round(tb["distinctiveness"],4),
        "salience_top":ts["name"],"salience_cat":ts["category"],"salience_d":round(ts["distinctiveness"],4),
        "salience_wins":ts["distinctiveness"]>tb["distinctiveness"],
    })
nr = pd.DataFrame(node_res)
db = nr["baseline_d"].values; ds = nr["salience_d"].values; diff = ds-db
mean_b,mean_s,mean_d = db.mean(),ds.mean(),diff.mean()
n_wins = nr["salience_wins"].sum()

try:
    if diff.std()>0: w_stat,w_p = wilcoxon(diff,alternative="greater")
    else: w_stat,w_p = np.nan,np.nan
except: w_stat,w_p = np.nan,np.nan
t_stat,t_p = ttest_rel(ds,db,alternative="greater") if (ds.std()>0 or db.std()>0) else (np.nan,np.nan)
success_rq2 = (mean_s>mean_b) and ((not np.isnan(w_p) and w_p<0.05) or (not np.isnan(t_p) and t_p<0.05))

print(f"{'RQ2: DISTINCTIVENESS':^60}")
print(SEP)
print(f"  {'Node':<6}  {'Baseline':<28}  {'Salience':<28}  Δ")
for _,r in nr.iterrows():
    d=r["salience_d"]-r["baseline_d"]
    print(f"  {r['node_id']:<6}  {r['baseline_top'][:26]:<28}  {r['salience_top'][:26]:<28}  {d:+.3f} {'✓' if r['salience_wins'] else '='}")
print(f"\n  Mean distinctiveness — Baseline: {mean_b:.4f}  Salience: {mean_s:.4f}")
print(f"  Mean Δ: {mean_d:+.4f}  Salience wins: {n_wins}/{len(nr)}")
wp = f"p={w_p:.4f}" if not np.isnan(w_p) else "n/a"
tp = f"p={t_p:.4f}" if not np.isnan(t_p) else "n/a"
print(f"  Wilcoxon {wp}  Paired-t {tp}")
print(f"  OUTCOME: {'✓ SUCCESS' if success_rq2 else '⚠ directional'}\n")

# ── Plots ─────────────────────────────────────────────────────────────────────
palette = {"base":"#7F8C8D","sal":"#2C5F3E","acc":"#D4A853","bg":"#F5F2EB"}

fig = plt.figure(figsize=(16,10))
fig.patch.set_facecolor(palette["bg"])
fig.suptitle("NYC Proof-of-Concept · Broadway Corridor · Real Google Maps Data",
             fontsize=13,fontweight="bold",y=0.99)
gs = gridspec.GridSpec(2,3,figure=fig,hspace=0.48,wspace=0.35)

# 1. Scatter baseline
ax1=fig.add_subplot(gs[0,0])
ax1.scatter(Xa,y,color=palette["base"],alpha=0.7,s=45,edgecolors="white",lw=0.5)
xs=np.linspace(Xa.min(),Xa.max(),100)
ax1.plot(xs,ra["beta"][0]+ra["beta"][1]*xs,color=palette["base"],lw=2)
ax1.set_xlabel("Baseline Score (z)"); ax1.set_ylabel("log(Review Count + 1)")
ax1.set_title(f"Model A — Baseline\nR² = {ra['r2']:.3f}",fontweight="bold")
ax1.set_facecolor("#FAFAF8"); ax1.grid(True,alpha=0.3)
# label notable points
for _,row in df.iterrows():
    if row["google_review_count"]>10000 or row["visual_score_raw"]>0.95:
        ax1.annotate(row["name"].split()[0],
            (row["baseline_score_z"],row["log_review"]),
            fontsize=7,color="#555",xytext=(4,2),textcoords="offset points")

# 2. Scatter salience
ax2=fig.add_subplot(gs[0,1])
ax2.scatter(Xb,y,color=palette["sal"],alpha=0.7,s=45,edgecolors="white",lw=0.5)
xs=np.linspace(Xb.min(),Xb.max(),100)
ax2.plot(xs,rb["beta"][0]+rb["beta"][1]*xs,color=palette["sal"],lw=2)
ax2.set_xlabel("Salience Score (z)"); ax2.set_ylabel("log(Review Count + 1)")
ax2.set_title(f"Model B — Salience\nR² = {rb['r2']:.3f}",fontweight="bold")
ax2.set_facecolor("#FAFAF8"); ax2.grid(True,alpha=0.3)
for _,row in df.iterrows():
    if row["google_review_count"]>10000 or row["visual_score_raw"]>0.95:
        ax2.annotate(row["name"].split()[0],
            (row["salience_score_z"],row["log_review"]),
            fontsize=7,color="#555",xytext=(4,2),textcoords="offset points")

# 3. R² bar
ax3=fig.add_subplot(gs[0,2])
bars=ax3.bar(["Baseline","Salience"],[ra["r2"],rb["r2"]],
    color=[palette["base"],palette["sal"]],width=0.5,edgecolor="white")
ax3.set_ylabel("R²"); ax3.set_title("R² Comparison",fontweight="bold")
ax3.set_ylim(0,max(ra["r2"],rb["r2"])*1.4)
for bar,val in zip(bars,[ra["r2"],rb["r2"]]):
    ax3.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,
        f"{val:.3f}",ha="center",va="bottom",fontsize=12,fontweight="bold")
ax3.set_facecolor("#FAFAF8"); ax3.grid(True,alpha=0.3,axis="y")
dr2_str = f"ΔR² = {dr2:+.3f}"
ax3.text(0.5,0.92,dr2_str,transform=ax3.transAxes,ha="center",fontsize=10,
    color=palette["sal"],fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.3",facecolor="#EEF3EE",edgecolor="#BBCCBB"))

# 4. Distinctiveness per node
ax4=fig.add_subplot(gs[1,0])
x=np.arange(len(nr)); w=0.35
ax4.bar(x-w/2,db,width=w,color=palette["base"],alpha=0.85,label="Baseline",edgecolor="white")
ax4.bar(x+w/2,ds,width=w,color=palette["sal"],alpha=0.85,label="Salience",edgecolor="white")
ax4.set_xticks(x); ax4.set_xticklabels(nr["node_id"])
ax4.set_ylabel("Distinctiveness"); ax4.set_title("Distinctiveness per Node",fontweight="bold")
ax4.legend(fontsize=9); ax4.set_facecolor("#FAFAF8"); ax4.grid(True,alpha=0.3,axis="y")

# 5. Mean distinctiveness
ax5=fig.add_subplot(gs[1,1])
bars2=ax5.bar(["Baseline","Salience"],[mean_b,mean_s],
    color=[palette["base"],palette["sal"]],width=0.5,edgecolor="white")
ax5.set_ylabel("Mean Distinctiveness")
ax5.set_title(f"Mean Distinctiveness\n(Δ={mean_d:+.4f}, +{mean_d/mean_b*100:.1f}%)",fontweight="bold")
ax5.set_ylim(0,max(mean_b,mean_s)*1.45)
for bar,val in zip(bars2,[mean_b,mean_s]):
    ax5.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,
        f"{val:.3f}",ha="center",va="bottom",fontsize=12,fontweight="bold")
ax5.set_facecolor("#FAFAF8"); ax5.grid(True,alpha=0.3,axis="y")

# 6. Per-node difference
ax6=fig.add_subplot(gs[1,2])
colors_d=[palette["sal"] if d>0 else ("#AAA" if d==0 else "#C0392B") for d in diff]
ax6.bar(nr["node_id"],diff,color=colors_d,edgecolor="white",alpha=0.85)
ax6.axhline(0,color="black",lw=1)
ax6.axhline(mean_d,color=palette["acc"],lw=2,linestyle="--",label=f"Mean Δ={mean_d:+.4f}")
ax6.set_ylabel("Δ Distinctiveness (Sal − Base)")
ax6.set_title("Per-Node Difference",fontweight="bold")
ax6.legend(fontsize=9); ax6.set_facecolor("#FAFAF8"); ax6.grid(True,alpha=0.3,axis="y")

plt.savefig("outputs/nyc_results.png",dpi=150,bbox_inches="tight",facecolor=palette["bg"])
plt.close()

# ── Save outputs ──────────────────────────────────────────────────────────────
df.to_csv("outputs/nyc_scored.csv",index=False)
nr.to_csv("outputs/nyc_distinctiveness.csv",index=False)
sens_df.to_csv("outputs/nyc_sensitivity.csv",index=False)

# ── Comparison table: Kigali (synthetic) vs NYC (real) ───────────────────────
comparison = pd.DataFrame([
    {"city":"Kigali (synthetic)","n_pois":41,"n_nodes":7,
     "baseline_r2":0.245,"salience_r2":0.448,"delta_r2":0.203,
     "delta_aic":12.8,"p_salience":"<0.001",
     "mean_distinct_base":0.381,"mean_distinct_sal":0.619,
     "distinct_pct_gain":"+62.5%","data_status":"Synthetic counts"},
    {"city":"NYC (real)","n_pois":len(df),"n_nodes":df['node_id'].nunique(),
     "baseline_r2":round(ra["r2"],3),"salience_r2":round(rb["r2"],3),"delta_r2":round(dr2,3),
     "delta_aic":round(daic,1),"p_salience":f"{pb[1]:.4f}",
     "mean_distinct_base":round(mean_b,3),"mean_distinct_sal":round(mean_s,3),
     "distinct_pct_gain":f"+{mean_d/mean_b*100:.1f}%","data_status":"Real Google Maps counts"},
])
comparison.to_csv("outputs/comparison_table.csv",index=False)

print(f"{'KIGALI vs NYC COMPARISON':^60}")
print(SEP)
print(f"  {'':20s}  {'Kigali':>12}  {'NYC':>12}")
print(f"  {'Baseline R²':20s}  {'0.245':>12}  {ra['r2']:>12.3f}")
print(f"  {'Salience R²':20s}  {'0.448':>12}  {rb['r2']:>12.3f}")
print(f"  {'ΔR²':20s}  {'+0.203':>12}  {dr2:>+12.3f}")
print(f"  {'ΔAIC':20s}  {'+12.8':>12}  {daic:>+12.1f}")
print(f"  {'p (salience β)':20s}  {'<0.001':>12}  {pb[1]:>12.4f}")
print(f"  {'Δ Distinctiveness':20s}  {'+62.5%':>12}  +{mean_d/mean_b*100:>10.1f}%")
print(SEP)
print("\n[✓] outputs/nyc_results.png")
print("[✓] outputs/nyc_scored.csv")
print("[✓] outputs/nyc_distinctiveness.csv")
print("[✓] outputs/comparison_table.csv")

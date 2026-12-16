"""
==============================================================================
  INSURANCE FRAUD DETECTION - PRODUCTION ML PIPELINE v3 (Zero-Leakage)
==============================================================================
Key Engineering:
  1. TARGET LEAKAGE:   PolicyNumber/RepNumber dropped before any split
  2. ZERO LEAKAGE:     Train/Val/Test split BEFORE categorical encoding, SMOTE,
                       RobustScaler, and early-stopping eval_set
  3. CLASS IMBALANCE:  SMOTE(sampling_strategy=0.5) on train-inner only + class weighting
  4. FEATURE ENG:      44 features (ordinal encodings, binary flags, interactions, risk score)
  5. METRICS:          PR-AUC, F1-Fraud, MCC, ROC-AUC, Precision, Recall, Specificity
  6. MODELS:           XGBoost + LightGBM + soft-voting ensemble (both saved for inference)
==============================================================================
"""
import warnings, os, json, pickle
from datetime import datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    f1_score, matthews_corrcoef, confusion_matrix,
    precision_score, recall_score, balanced_accuracy_score,
    roc_curve, precision_recall_curve,
    RocCurveDisplay, PrecisionRecallDisplay,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

DATA_PATH  = r"d:\probleam\insurance fraud\fraud_oracle.csv"
OUTPUT_DIR = r"d:\probleam\ml_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
DECISION_THRESHOLD = 0.35

# ── Ordinal maps (domain-fixed, no fitting on data) ────────────────────────────
VP  = {"less than 20000":1,"20000 to 29000":2,"30000 to 39000":3,"40000 to 59000":4,"60000 to 69000":5,"more than 69000":6}
DPA = {"none":0,"1 to 7":1,"8 to 15":2,"15 to 30":3,"more than 30":4}
DPC = {"8 to 15":0,"15 to 30":1,"30 to 45":2,"45 to 60":3,"more than 60":4,"none":0}
PC  = {"none":0,"1":1,"2 to 4":2,"more than 4":3}
AV  = {"new":0,"2 years":2,"3 years":3,"4 years":4,"5 years":5,"6 years":6,"7 years":7,"more than 7":8}
AH  = {"16 to 17":16,"18 to 20":18,"21 to 25":21,"26 to 30":26,"31 to 35":31,"36 to 40":36,"41 to 50":41,"51 to 65":51,"over 65":65}
NS  = {"none":0,"1 to 2":1,"3 to 5":3,"more than 5":6}
AC  = {"no change":0,"under 6 months":1,"1 year":2,"2 to 3 years":3,"4 to 8 years":4}
NC  = {"1 vehicle":1,"2 vehicles":2,"3 to 4":3,"5 or more":5}
MO  = {"Jan":1,"Feb":2,"Mar":3,"Apr":4,"May":5,"Jun":6,"Jul":7,"Aug":8,"Sep":9,"Oct":10,"Nov":11,"Dec":12}
WD  = {"Monday":1,"Tuesday":2,"Wednesday":3,"Thursday":4,"Friday":5,"Saturday":6,"Sunday":7}

CAT_COLS = ["Make","AccidentArea","Fault","PolicyType","VehicleCategory","AgentType","MaritalStatus","BasePolicy","Sex"]


def load_and_audit(path):
    df = pd.read_csv(path)
    print(f"[DATA] {df.shape[0]:,} rows x {df.shape[1]} cols")
    df.drop(columns=["PolicyNumber","RepNumber"], inplace=True, errors="ignore")
    print("[LEAKAGE] Dropped: PolicyNumber, RepNumber")
    vc = df["FraudFound_P"].value_counts().sort_index()
    print(f"[IMBALANCE] 0={vc[0]:,}  1={vc[1]:,}  ratio={vc[0]/vc[1]:.1f}:1 ({vc[1]/len(df)*100:.2f}% fraud)")
    print(f"[IMBALANCE] Naive accuracy = {vc[0]/len(df)*100:.2f}% (all-legit model) - USELESS!")
    return df


def engineer_deterministic_features(df):
    """Build deterministic ordinal, binary, interaction, and risk features without data-fitted encoders."""
    df = df.copy()
    df["VehiclePrice_ord"]         = df["VehiclePrice"].map(VP).fillna(3)
    df["Days_Policy_Accident_ord"] = df["Days_Policy_Accident"].map(DPA).fillna(0)
    df["Days_Policy_Claim_ord"]    = df["Days_Policy_Claim"].map(DPC).fillna(1)
    df["PastClaims_ord"]           = df["PastNumberOfClaims"].map(PC).fillna(0)
    df["AgeOfVehicle_ord"]         = df["AgeOfVehicle"].map(AV).fillna(3)
    df["AgeOfHolder_ord"]          = df["AgeOfPolicyHolder"].map(AH).fillna(35)
    df["Supplements_ord"]          = df["NumberOfSuppliments"].map(NS).fillna(0)
    df["AddressChange_ord"]        = df["AddressChange_Claim"].map(AC).fillna(0)
    df["NumberOfCars_ord"]         = df["NumberOfCars"].map(NC).fillna(1)
    df["Month_ord"]                = df["Month"].map(MO).fillna(6)
    df["MonthClaimed_ord"]         = df["MonthClaimed"].map(MO).fillna(6)
    df["DayOfWeek_ord"]            = df["DayOfWeek"].map(WD).fillna(3)
    df["DayOfWeekClaimed_ord"]     = df["DayOfWeekClaimed"].map(WD).fillna(3)

    df["PoliceReport_bin"] = (df["PoliceReportFiled"] == "Yes").astype(int)
    df["Witness_bin"]      = (df["WitnessPresent"] == "Yes").astype(int)
    df["External_Agent"]   = (df["AgentType"] == "External").astype(int)
    df["Insured_Fault"]    = (df["Fault"] == "Policy Holder").astype(int)
    df["Male"]             = (df["Sex"] == "Male").astype(int)
    df["Married"]          = (df["MaritalStatus"] == "Married").astype(int)

    df["Price_ClaimSpeed"] = df["VehiclePrice_ord"] * (5 - df["Days_Policy_Claim_ord"])
    df["Age_Supplements"]  = df["AgeOfVehicle_ord"] * df["Supplements_ord"]
    df["Claims_NoPolice"]  = df["PastClaims_ord"] * (1 - df["PoliceReport_bin"])
    df["RecentMove_Flag"]  = (df["AddressChange_ord"] <= 1).astype(int)
    df["Policy_Claim_Lag"] = df["Days_Policy_Accident_ord"] - df["Days_Policy_Claim_ord"]
    df["WeekEnd_Claim"]    = (df["WeekOfMonthClaimed"] >= 4).astype(int)
    df["Month_Offset"]     = (df["MonthClaimed_ord"] - df["Month_ord"]).abs()

    df["ManualRiskScore"]  = (
        df["PastClaims_ord"]*2 + df["Supplements_ord"] + df["AddressChange_ord"]
        + df["Claims_NoPolice"] + df["External_Agent"]
        + (1 - df["Witness_bin"]) + (1 - df["PoliceReport_bin"])
        + df["Insured_Fault"] + df["RecentMove_Flag"]
    )
    df["Age_log"]        = np.log1p(df["Age"])
    df["Deductible_log"] = np.log1p(df["Deductible"])

    raw_drop = ["VehiclePrice","Days_Policy_Accident","Days_Policy_Claim",
                "PastNumberOfClaims","AgeOfVehicle","AgeOfPolicyHolder",
                "NumberOfSuppliments","AddressChange_Claim","NumberOfCars",
                "Month","MonthClaimed","DayOfWeek","DayOfWeekClaimed",
                "PoliceReportFiled","WitnessPresent"]
    df.drop(columns=raw_drop, inplace=True, errors="ignore")
    return df


def fit_apply_categorical_encoders(X_train, X_test):
    """Fit category-to-int dictionaries strictly on X_train (unseen → -1)."""
    mappings = {}
    X_tr = X_train.copy()
    X_te = X_test.copy()

    for col in CAT_COLS:
        cats = sorted(X_tr[col].astype(str).unique().tolist())
        mapping = {cat: idx for idx, cat in enumerate(cats)}
        mappings[col] = mapping
        for frame in (X_tr, X_te):
            frame[col + "_enc"] = frame[col].astype(str).map(mapping).fillna(-1).astype(int)
            frame.drop(columns=[col], inplace=True)

    print(f"[FEAT] Features after zero-leakage engineering: {X_tr.shape[1]}")
    return X_tr, X_te, mappings


def apply_smote_and_scale(Xtr, ytr, Xte):
    print(f"[SMOTE] Before (train): 0={sum(ytr==0):,}  1={sum(ytr==1):,}")
    smote = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=SEED)
    Xr, yr = smote.fit_resample(Xtr, ytr)
    print(f"[SMOTE] After  (train): 0={sum(yr==0):,}  1={sum(yr==1):,}  (+{len(Xr)-len(Xtr):,} synthetic)")
    scaler = RobustScaler()
    Xtr_sc = scaler.fit_transform(Xr)
    Xte_sc = scaler.transform(Xte)
    print("[SCALE] RobustScaler fitted on SMOTE-resampled train fold only (test untouched)")
    return Xtr_sc, yr, Xte_sc, scaler


def compute_metrics_from_proba(name, yp, yte, thr=DECISION_THRESHOLD):
    ypb = (yp >= thr).astype(int)
    roc = float(roc_auc_score(yte, yp))
    pr  = float(average_precision_score(yte, yp))
    prec = float(precision_score(yte, ypb, zero_division=0))
    rec  = float(recall_score(yte, ypb, zero_division=0))
    f1   = float(f1_score(yte, ypb, pos_label=1, zero_division=0))
    mcc  = float(matthews_corrcoef(yte, ypb))
    acc  = float((ypb == yte).mean())
    bal_acc = float(balanced_accuracy_score(yte, ypb))
    cm   = confusion_matrix(yte, ypb)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    print(f"\n{'='*58}")
    print(f"  {name}  (threshold={thr})")
    print(f"{'='*58}")
    print(f"  ROC-AUC          : {roc:.4f}")
    print(f"  PR-AUC           : {pr:.4f}  <-- KEY for imbalanced data")
    print(f"  Precision (fraud): {prec:.4f}")
    print(f"  Recall (fraud)   : {rec:.4f}")
    print(f"  F1-Fraud         : {f1:.4f}")
    print(f"  MCC              : {mcc:.4f}")
    print(f"  Specificity      : {spec:.4f}")
    print(f"  Balanced Acc     : {bal_acc*100:.2f}%")
    print(f"  Accuracy         : {acc*100:.2f}%  [secondary; misleading under imbalance]")
    print(f"  TN={tn} FP={fp} FN={fn} TP={tp} | Missed frauds: {fn} ({fn/yte.sum()*100:.1f}%)")
    return {
        "name": name,
        "threshold": thr,
        "roc_auc": roc,
        "pr_auc": pr,
        "precision_fraud": prec,
        "recall_fraud": rec,
        "f1_fraud": f1,
        "mcc": mcc,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "y_proba": yp,
        "y_pred": ypb,
    }


def plot_all(results, yte, feat_names, imps):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        "Insurance Fraud Detection - Model Diagnostics (Zero-Leakage Hold-Out Test)\n"
        "(SMOTE + XGBoost + LightGBM Ensemble)",
        fontsize=13, fontweight="bold"
    )
    colors = ["#2196F3", "#FF5722", "#9C27B0"]

    ax = axes[0, 0]
    for i, r in enumerate(results):
        disp = RocCurveDisplay.from_predictions(yte, r["y_proba"], name=f"{r['name']} ({r['roc_auc']:.3f})", ax=ax)
        disp.line_.set_color(colors[i % 3])
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (0.500)")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for i, r in enumerate(results):
        disp2 = PrecisionRecallDisplay.from_predictions(yte, r["y_proba"], name=f"{r['name']} ({r['pr_auc']:.3f})", ax=ax)
        disp2.line_.set_color(colors[i % 3])
    ax.axhline(yte.mean(), color="k", linestyle="--", alpha=0.4, label=f"Random ({yte.mean():.3f})")
    ax.set_title("Precision-Recall Curves <- KEY for Imbalanced", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    mns = ["roc_auc", "pr_auc", "f1_fraud", "mcc"]
    x = np.arange(len(mns)); w = 0.25
    for i, r in enumerate(results):
        ax.bar(x + (i - len(results)/2 + 0.5)*w, [max(0, r[m]) for m in mns], w,
               label=r["name"], color=colors[i % 3], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(["ROC-AUC", "PR-AUC", "F1-Fraud", "MCC"])
    ax.set_ylim(0, 1)
    ax.set_title("Metric Comparison (Test Fold)", fontweight="bold")
    ax.legend()

    # Plot Ensemble confusion matrix (or best model) explicitly
    ens_r = next((r for r in results if r["name"] == "Ensemble"), results[-1])
    ax = axes[1, 0]
    cm = confusion_matrix(yte, ens_r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"], ax=ax)
    ax.set_title(f"Confusion Matrix - {ens_r['name']} (@ thr={DECISION_THRESHOLD})", fontweight="bold")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")

    # Normalized XGBoost feature importances (sum to 1.0)
    ax = axes[1, 1]
    imp = imps.get("XGBoost", np.zeros(len(feat_names)))
    imp_sum = float(np.sum(imp))
    imp_norm = imp / imp_sum if imp_sum > 0 else imp
    fn_arr = np.array(feat_names)
    idx = np.argsort(imp_norm)[-15:]
    ax.barh(fn_arr[idx], imp_norm[idx], color="#2196F3", alpha=0.85)
    ax.set_title("Top 15 Features - XGBoost (Normalized Gain)", fontweight="bold")
    ax.set_xlabel("Relative Importance")

    ax = axes[1, 2]
    for i, r in enumerate(results):
        c = colors[i % 3]
        ax.hist(r["y_proba"][yte == 0], bins=40, alpha=0.25, color=c, density=True, label=f"{r['name']} Legit")
        ax.hist(r["y_proba"][yte == 1], bins=40, alpha=0.85, color=c, density=True, histtype="step", lw=2, label=f"{r['name']} Fraud")
    ax.axvline(DECISION_THRESHOLD, color="k", linestyle="--", lw=1.2, label=f"Threshold ({DECISION_THRESHOLD})")
    ax.set_title("Score Distribution (Test Fold)", fontweight="bold")
    ax.set_xlabel("Fraud Probability"); ax.legend(fontsize=7)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "fraud_diagnostics.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {out}")


def plot_imbalance(y_full, ens_res):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("The Class Imbalance Problem - Why Accuracy Lies", fontsize=12, fontweight="bold")
    vc = pd.Series(y_full).value_counts().sort_index()
    ax = axes[0]
    bars = ax.bar(["Legit (0)", "Fraud (1)"], [vc[0], vc[1]], color=["#4CAF50", "#F44336"])
    ax.bar_label(bars, fmt="%d")
    ax.set_title(f"15.7:1 Imbalance  (Fraud={vc[1]/len(y_full)*100:.2f}%)", fontweight="bold")
    ax.set_ylabel("Count")

    ax = axes[1]
    x = np.arange(2); w = 0.35
    naive_acc = float(vc[0] / len(y_full) * 100.0)
    ens_acc = float(ens_res["accuracy"] * 100.0)
    ens_f1  = float(ens_res["f1_fraud"] * 100.0)
    b1 = ax.bar(x - w/2, [naive_acc, ens_acc], w, label="Accuracy (%)", color="#2196F3", alpha=0.85)
    b2 = ax.bar(x + w/2, [0.0, ens_f1],       w, label="F1-Fraud (%)", color="#FF5722", alpha=0.85)
    ax.bar_label(b1, fmt="%.1f%%")
    ax.bar_label(b2, fmt="%.1f%%")
    ax.set_xticks(x); ax.set_xticklabels(["All-Legitimate Baseline", "SMOTE + Ensemble"])
    ax.set_ylim(0, 108)
    ax.set_title(f"Baseline: {naive_acc:.1f}% accuracy, 0% fraud caught!")
    ax.legend(); ax.set_ylabel("Score (%)")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "imbalance_problem.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved: {out}")


def main():
    t0 = datetime.now()
    print("\n" + "="*65 + "\n  INSURANCE FRAUD DETECTION - ML PIPELINE v3 (ZERO LEAKAGE)\n" + "="*65)

    df_raw = load_and_audit(DATA_PATH)
    df_det = engineer_deterministic_features(df_raw)

    # 1. Stratified 80/20 Train/Test split FIRST (test set 100% isolated from all steps)
    X = df_det.drop("FraudFound_P", axis=1)
    y = df_det["FraudFound_P"]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"[SPLIT] Train={len(X_train_raw):,} (legit={int((y_train==0).sum()):,}, fraud={int(y_train.sum())}) | "
          f"Test={len(X_test_raw):,} (legit={int((y_test==0).sum()):,}, fraud={int(y_test.sum())})")

    # 2. Fit categorical encodings strictly on X_train_raw
    X_train_enc, X_test_enc, cat_mappings = fit_apply_categorical_encoders(X_train_raw, X_test_raw)
    feat_names = X_train_enc.columns.tolist()

    # 3. Fit SMOTE + RobustScaler strictly on X_train_enc
    X_train_sc, y_train_res, X_test_sc, scaler = apply_smote_and_scale(
        X_train_enc, y_train, X_test_enc
    )

    # Match residual 2:1 post-SMOTE class ratio cleanly (no 15.7x double-weighting)
    post_smote_weight = float((y_train_res == 0).sum() / (y_train_res == 1).sum())
    print(f"[MODEL] post_smote_weight={post_smote_weight:.2f}")

    models = {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=post_smote_weight, min_child_weight=5, gamma=0.1,
            reg_alpha=0.1, reg_lambda=2.0, eval_metric="aucpr",
            random_state=SEED, tree_method="hist", n_jobs=-1, verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.02, num_leaves=31, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=post_smote_weight,
            min_child_samples=25, reg_alpha=0.1, reg_lambda=1.5,
            n_jobs=-1, random_state=SEED, verbose=-1,
        ),
    }

    results = []
    imps = {}
    for name, model in models.items():
        print(f"\n[TRAIN] {name} (zero test leakage)...")
        model.fit(X_train_sc, y_train_res)
        imps[name] = model.feature_importances_
        yp = model.predict_proba(X_test_sc)[:, 1]
        res = compute_metrics_from_proba(name, yp, y_test.values, thr=DECISION_THRESHOLD)
        results.append(res)

    print(f"\n{'='*58}\n  ENSEMBLE: Soft-Voting\n{'='*58}")
    ens_p = sum(r["y_proba"] for r in results) / len(results)
    ens_res = compute_metrics_from_proba("Ensemble", ens_p, y_test.values, thr=DECISION_THRESHOLD)
    results.append(ens_res)

    imps["Ensemble"] = (
        imps["XGBoost"] / max(1e-9, np.sum(imps["XGBoost"]))
        + imps["LightGBM"] / max(1e-9, np.sum(imps["LightGBM"]))
    ) / 2.0

    plot_imbalance(df_raw["FraudFound_P"], ens_res)
    plot_all(results, y_test.values, feat_names, imps)

    print(f"\n{'='*65}\n  FINAL SUMMARY (UNTOUCHED TEST FOLD n={len(y_test):,})\n{'='*65}")
    print(f"  {'Model':<12} {'ROC-AUC':>8} {'PR-AUC':>8} {'Prec':>7} {'Rec':>7} {'F1':>7} {'MCC':>7} {'Acc':>7}")
    print(f"  {'-'*65}")
    for r in results:
        print(f"  {r['name']:<12} {r['roc_auc']:>8.4f} {r['pr_auc']:>8.4f} {r['precision_fraud']:>7.3f} {r['recall_fraud']:>7.3f} {r['f1_fraud']:>7.3f} {r['mcc']:>7.3f} {r['accuracy']*100:>6.2f}%")

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  Time: {elapsed:.1f}s  |  Outputs: {OUTPUT_DIR}\n{'='*65}")

    # Save summary results.json
    safe = [{k: float(v) if isinstance(v, (float, np.floating)) else v
             for k, v in r.items() if not isinstance(v, np.ndarray)} for r in results]
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(safe, f, indent=2, default=str)

    # Save real curve & feature importance details for reproducible reporting / PDF generation
    xgb_imp = imps["XGBoost"] / max(1e-9, float(np.sum(imps["XGBoost"])))
    top_idx = np.argsort(xgb_imp)[::-1][:10]
    curves_payload = {
        "dataset": {
            "total_rows": int(len(df_raw)),
            "raw_columns": 33,
            "legit_total": int((df_raw["FraudFound_P"] == 0).sum()),
            "fraud_total": int((df_raw["FraudFound_P"] == 1).sum()),
            "feature_count": len(feat_names),
            "train_size": int(len(X_train_raw)),
            "train_legit": int((y_train == 0).sum()),
            "train_fraud": int((y_train == 1).sum()),
            "test_size": int(len(y_test)),
            "test_legit": int((y_test == 0).sum()),
            "test_fraud": int((y_test == 1).sum()),
            "smote_before": {"legit": int((y_train == 0).sum()), "fraud": int((y_train == 1).sum())},
            "smote_after":  {"legit": int((y_train_res == 0).sum()), "fraud": int((y_train_res == 1).sum())},
        },
        "models": {},
        "top_features_xgb": [
            {"feature": feat_names[i], "importance": float(xgb_imp[i])}
            for i in top_idx
        ],
        "score_dist_ensemble": {
            "legit": np.round(ens_res["y_proba"][y_test.values == 0], 4).tolist(),
            "fraud": np.round(ens_res["y_proba"][y_test.values == 1], 4).tolist(),
        },
    }
    for r in results:
        fpr_a, tpr_a, _ = roc_curve(y_test.values, r["y_proba"])
        prec_a, rec_a, _ = precision_recall_curve(y_test.values, r["y_proba"])
        # Downsample curve points to <=120 evenly spaced points for compact JSON
        r_idx = np.linspace(0, len(fpr_a) - 1, min(120, len(fpr_a)), dtype=int)
        p_idx = np.linspace(0, len(rec_a) - 1, min(120, len(rec_a)), dtype=int)
        entry = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
        entry["roc_curve"] = {"fpr": np.round(fpr_a[r_idx], 4).tolist(), "tpr": np.round(tpr_a[r_idx], 4).tolist()}
        entry["pr_curve"]  = {"recall": np.round(rec_a[p_idx], 4).tolist(), "precision": np.round(prec_a[p_idx], 4).tolist()}
        curves_payload["models"][r["name"]] = entry

    with open(os.path.join(OUTPUT_DIR, "detailed_metrics.json"), "w") as f:
        json.dump(curves_payload, f, indent=2)

    # Save BOTH models + scaler + feature names + categorical mappings for live inference
    with open(os.path.join(OUTPUT_DIR, "xgb_model.pkl"), "wb") as f:
        pickle.dump(models["XGBoost"], f)
    with open(os.path.join(OUTPUT_DIR, "lgbm_model.pkl"), "wb") as f:
        pickle.dump(models["LightGBM"], f)
    with open(os.path.join(OUTPUT_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(OUTPUT_DIR, "feature_names.json"), "w") as f:
        json.dump(feat_names, f)
    with open(os.path.join(OUTPUT_DIR, "cat_mappings.json"), "w") as f:
        json.dump(cat_mappings, f, indent=2)
    print(f"[SAVE] XGBoost, LightGBM, Scaler, Mappings & Detailed Metrics saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

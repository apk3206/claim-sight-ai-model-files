import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, matthews_corrcoef
from imblearn.over_sampling import SMOTE
import xgboost as xgb

DATA_PATH = r"d:\probleam\insurance fraud\fraud_oracle.csv"
df = pd.read_csv(DATA_PATH)
df.drop(columns=["PolicyNumber", "RepNumber"], inplace=True, errors="ignore")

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

df["PoliceReport_bin"] = (df["PoliceReportFiled"]=="Yes").astype(int)
df["Witness_bin"]      = (df["WitnessPresent"]=="Yes").astype(int)
df["External_Agent"]   = (df["AgentType"]=="External").astype(int)
df["Insured_Fault"]    = (df["Fault"]=="Policy Holder").astype(int)
df["Male"]             = (df["Sex"]=="Male").astype(int)
df["Married"]          = (df["MaritalStatus"]=="Married").astype(int)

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
    + (1-df["Witness_bin"]) + (1-df["PoliceReport_bin"])
    + df["Insured_Fault"] + df["RecentMove_Flag"]
)
df["Age_log"]        = np.log1p(df["Age"])
df["Deductible_log"] = np.log1p(df["Deductible"])

for col in ["Make","AccidentArea","Fault","PolicyType","VehicleCategory","AgentType","MaritalStatus","BasePolicy","Sex"]:
    le = LabelEncoder()
    df[col+"_enc"] = le.fit_transform(df[col].astype(str))

raw_drop = ["VehiclePrice","Days_Policy_Accident","Days_Policy_Claim",
            "PastNumberOfClaims","AgeOfVehicle","AgeOfPolicyHolder",
            "NumberOfSuppliments","AddressChange_Claim","NumberOfCars",
            "Month","MonthClaimed","DayOfWeek","DayOfWeekClaimed",
            "PoliceReportFiled","WitnessPresent","Make","AccidentArea",
            "Fault","PolicyType","VehicleCategory","AgentType",
            "MaritalStatus","BasePolicy","Sex"]
df.drop(columns=raw_drop, inplace=True, errors="ignore")

X = df.drop("FraudFound_P", axis=1)
y = df["FraudFound_P"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

smote = SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=42)
Xtr_res, ytr_res = smote.fit_resample(Xtr, ytr)
scaler = RobustScaler()
Xtr_res_scaled = scaler.fit_transform(Xtr_res)
Xte_scaled = scaler.transform(Xte)

pos_weight = (ytr==0).sum()/(ytr==1).sum()

model = xgb.XGBClassifier(
    n_estimators=600, learning_rate=0.03, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=pos_weight, min_child_weight=3, gamma=0.1,
    reg_alpha=0.05, reg_lambda=1.5, eval_metric="aucpr",
    early_stopping_rounds=50, random_state=42,
    tree_method="hist", n_jobs=-1, verbosity=0,
)
model.fit(Xtr_res_scaled, ytr_res, eval_set=[(Xte_scaled, yte)], verbose=False)

yp = model.predict_proba(Xte_scaled)[:, 1]

print("\n--- SWEEP TABLE ---")
print("| Threshold | Recall (Fraud caught) | Precision | F1-Fraud | MCC | F2-Score | False Positives | Missed Frauds |")
print("|-----------|-----------------------|-----------|----------|-----|----------|-----------------|---------------|")

for thr in [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ypb = (yp >= thr).astype(int)
    rec = recall_score(yte, ypb)
    prec = precision_score(yte, ypb, zero_division=0)
    f1 = f1_score(yte, ypb, zero_division=0)
    mcc = matthews_corrcoef(yte, ypb)
    f2 = (5 * prec * rec) / (4 * prec + rec) if (4 * prec + rec) > 0 else 0
    cm = confusion_matrix(yte, ypb)
    tn, fp, fn, tp = cm.ravel()
    print(f"| {thr:.2f}      | {rec*100:6.1f}% ({tp}/{yte.sum()})    | {prec*100:8.1f}%  | {f1:.4f}   | {mcc:.4f} | {f2:.4f}   | {fp:<15} | {fn:<13} |")

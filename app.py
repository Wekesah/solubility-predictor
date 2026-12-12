import os

import json
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    Crippen,
    rdMolDescriptors,    
    Lipinski,
    Draw,
    rdFingerprintGenerator,    
)
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Molecular Property Prediction", page_icon="🧪")

DATA_FILE = "delaney-processed.csv"
FP_BITS = 512

DESC_NAMES = [
    "MolWt",
    "LogP",
    "MolMR",
    "TPSA",
    "RotBonds",
    "HDonors",
    "HAcceptors",
    "Rings",
    "HeavyAtoms",
    "AromaticProp",
    "FractionCSP3",
]
BIT_COLS = [f"Bit_{i}" for i in range(FP_BITS)]
ALL_COLS = DESC_NAMES + BIT_COLS

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)

def descriptors(mol):
    heavy = mol.GetNumHeavyAtoms()
    aromatic = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "MolMR": Crippen.MolMR(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "RotBonds": Lipinski.NumRotatableBonds(mol),
        "HDonors": Lipinski.NumHDonors(mol),
        "HAcceptors": Lipinski.NumHAcceptors(mol),
        "Rings": rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtoms": heavy,      
        "AromaticProp": aromatic / heavy if heavy else 0,
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
    }

def featurize(smiles):
    """Returns (mol, descriptor dict, full feature vector) or None if valid"""
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    d = descriptors(mol)
    bits = np.array(list(fpgen.GetFingerprint(mol)), dtype=float)
    
    full = np.concatenate([[d[k] for k in DESC_NAMES], bits])
    return mol, d, full

@st.cache_resource(show_spinner="Training modelsmon the ESOL dataset...")
def train_models():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATA_FILE)
    df = pd.read_csv(path)
    df = df[["smiles","measured log solubility in mols per litre"]]
    df.columns = ["smiles", "logS"]
    
    rows, targets = [], []
    for s, y in zip(df['smiles'], df['logS']):
        out = featurize(s)
        if out is not None:
            rows.append(out[2])
            targets.append(y)
    
    x = pd.DataFrame(rows, columns=ALL_COLS)
    y = pd.Series(targets)
    X_tr, X_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=42)
    
    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
        ),
    }
    
    results, preds = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        preds[name] = p
        results.append(
            {
                "Model": name,
                "R²": round(r2_score(y_te, p), 3),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_te, p))), 3),
                "MAE": round(mean_absolute_error(y_te, p), 3),
            }
        )
    
    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_name = results_df.loc[0, "Model"]

    return {
        "models": models,
        "best_name": best_name,
        "results": results_df,
        "y_te": y_te.to_numpy(),
        "preds": preds,
        "ranges": X_tr[DESC_NAMES].agg(["min", "max"]),
        "medians": X_tr.median(),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }
@st.cache_data(show_spinner=False)
def name_to_smiles(name):
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + urllib.parse.quote(name.strip())
        + "/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.load(r)
        props = data["PropertyTable"]["Properties"][0]
        for k, v in props.items():
            if "SMILES" in k and isinstance(v, str):
                return v
    except Exception:
        return None
    return None
        
def solubility_class(logS):
    if logS > -1:
        return "Very soluble"
    if logS > -3:
        return "Soluble"
    if logS > -5:
        return "Poorly soluble"
    return "Practically insoluble"
    
def predict_row(model, row):
    return float(model.predict(pd.DataFrame([row.to_numpy()], columns=ALL_COLS))[0])

def explain(model, x, medians):
    """One-at-a-time sensitivity: how much does each feature move the prediction away from what a typical (median) molecule would give?"""
    row = x.iloc[0]
    base = predict_row(model, row)
    rows = []
    for name in DESC_NAMES:
        r2 = row.copy()
        r2[name] = medians[name]
        rows.append((name, base - predict_row(model, r2)))
    r3 = row.copy()
    r3[BIT_COLS] = medians[BIT_COLS]
    rows.append(("Structure (fingerprint)", base - predict_row(model, r3))) 
    out = pd.DataFrame(rows, columns=["Feature", "Effect on logS"])
    out["abs"] = out["Effect on logS"].abs()
    return out.sort_values("abs", ascending=True).drop(columns="abs")

bundle = train_models()
models = bundle["models"]
best_name = bundle["best_name"]
best_model = models[best_name]
best_rmse = float(bundle["results"].loc[0, "RMSE"])
top_two = list(bundle["results"]["Model"].head(2))

st.title("🧪 Molecular Solubility Predictor")
st.write(
    "Enter a molecule as a SMILES string. Three machine learning models trained on the "
    "ESOL (Delaney) dataset predict its aqueous solubility (logS, mo/L), and the "
    f"best-performing one (**{best_name}**) gives the main results."
)
tab1, tab2, tab3, = st.tabs(
    ["🔬 single molecule", "📄 Batch (CSV)", "📊 Model performance"]
)

#....Single molecule....#
with tab1:
    examples = {
       "Ethanol": "CCO",
       "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
       "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
       "Benzene": "c1ccccc1",
      "Naphthalene": "c1ccc2ccccc2c1",
       "Chloroform": "C(Cl)(Cl)Cl",
       "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
       "Paracetamol": "CC(=O)NC1=CC=C(C=C1)O",
       "Glucose": "OCC1OC(O)C(O)C(O)C1O",
    }
    choice = st.selectbox("Try an example", ["Type your own"] + list(examples))
    default = examples.get(choice, "")
    batch_options = st.session_state.get("batch_options", {})
    if batch_options:
        pick = st.selectbox(
            "Or pick from your uploaded batch", ["(none)"] + list(batch_options)
        )
        if pick != "(none)":
            default = batch_options[pick]
    user_input = st.text_input(
        "SMILES or compound name", value=default, placeholder="e.g. CCO or aspirin"
    )
    smiles = user_input.strip().strip('"').strip()
    if smiles and Chem.MolFromSmiles(smiles) is None:
        found = name_to_smiles(smiles)
        if found:
            st.info(f"Found '{smiles}' on PubChem: {found}")
            smiles = found
        else:
            st.warning("Not found on PubChem. Check the spelling or enter a SMILES.")

    if smiles:
        out = featurize(smiles)
        if out is None:
            st.error("That is not a valid SMILES string. Check it and try again.")
    
        else:
            mol, d, full = out
            x = pd.DataFrame([full], columns=ALL_COLS)
            logS = float(best_model.predict(x)[0])
            g_per_1 = (10**logS) * d["MolWt"]
        
            # confidence: agreement between the two best models + training range
            two_preds = [float(models[n].predict(x)[0]) for n in top_two]  
            spread = abs(two_preds[0] - two_preds[1])
            rng = bundle["ranges"]
            in_range = rng.loc["min", "MolWt"] <= d["MolWt"] <= rng.loc["max", "MolWt"] 
            if not in_range or spread >= 0.7:
                confidence = "Low"
            elif spread >= 0.3:
                confidence = "Medium"
            else:
                confidence = "High"
        
            c1, c2 = st.columns(2)
            with c1:
                st.image(Draw.MolToImage(mol, size=(300, 300)))
            with c2:
                st.metric("Predicted logS", f"{logS:.2f}")
                st.write(
                    f"Typical range: **{logS - best_rmse:.2f} to {logS + best_rmse:.2f}**"
                )
                st.metric("About (g/L)", f"{g_per_1:.2f}")
                st.write(f"**{solubility_class(logS)}**")
                st.caption(f"Model: {best_name}")
            
            st.markdown(f"**Confidence: {confidence}**")
            st.caption(
                f"The range is ±{best_rmse:.2f} logS, the best model's typical error on "
                f"held-out test molecules. The two best models differ by {spread:.2f} logS "
                "on this molecule."
            )
            if not in_range:
                st.warning(
                    "This molecule's weight is outside the range the models were "
                    "trained on, so treat this prediction with extra caution."   
                )
            st.subheader("Why this prediction?")
            expl = explain(best_model, x, bundle["medians"])
            fig, ax = plt.subplots(figsize=(6, 4.5)) 
            colors = ["tab:green" if v > 0 else "tab:red" for v in expl["Effect on logS"]]
            ax.barh(expl["Feature"], expl["Effect on logS"], color=colors)
            ax.axvline(0, color="grey", linewidth=0.8)
            ax.set_xlabel("Effect on predicted logS")
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Green bars push the prediction towards higher solubility, red towards "
                "lower, compared with a typical molecule in the training data. This is "
                "an approximate one-feature-at-a-time explanation, not an exact attribution."
            )
            st.subheader("All three models")
            comp = pd.DataFrame(
                {
                    "Model": list(models),
                    "Predicted logS": [
                        round(float(m.predict(x)[0]), 2) for m in models.values()
                    ],
                }
            )
            st.dataframe(comp, hide_index=True)
             
            st.subheader("Descriptors")
            st.dataframe(pd.DataFrame([d]).round(2), hide_index=True)
            
  #.........Batch........#
with tab2:
      st.write("Upload a csv with a column named **smiles** to predict many molecules at once.")
      up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
      if up is not None:
          data = pd.read_excel(up) if up.name.lower().endswith(".xlsx") else pd.read_csv(up)
          col = next((c for c in data.columns if c.strip().lower() == "smiles"), None)
          if col is None:
              st.error("No column named 'smiles' was found in your file." )
          else:
              feats = [featurize(s) for s in data[col]]
              ok = [i for i, f in enumerate(feats) if f is not None]
              name_col = next((c for c in data.columns if c.strip().lower() == "name"), None)
              batch_options = {}
              for i in ok:
                  smi = str(data[col].iloc[i]).strip()
                  label = f"{data[name_col].iloc[i]} - {smi}" if name_col else smi
                  batch_options[label] = smi
              if st.session_state.get("batch_options") != batch_options:
                  st.session_state["batch_options"] = batch_options
                  st.rerun()   
              result = data.copy()
              result["Predicted logS"] = np.nan
              result["Class"] = "Invalid SMILES"
              if ok:
                  xb = pd.DataFrame([feats[i][2] for i in ok], columns=ALL_COLS)
                  p = best_model.predict(xb)
                  result.loc[ok, "Predicted logS"] = np.round(p, 2)
                  result.loc[ok, "Class"] = [solubility_class(v) for v in p]
              bad = len(data) - len(ok)    
              st.success(f"Predicted {len(ok)} molecules.")    
              if bad:    
                  st.warning(f"{bad} row(s) had an invalid SMILES and were skipped.")
              st.dataframe(result, hide_index=True)    
              st.download_button(
                  "↓ Download results (CSV)",
                  result.to_csv(index=False).encode("utf-8"),
                  file_name="solubility_predictions.csv",
                  mime="text/csv",
              )   
                  
 #.......Performance.......#                  
with tab3:
    st.subheader("Model comparison (test set)")
    st.dataframe(bundle["results"], hide_index=True)
    st.caption(
        f"{bundle['n_train']} training molecules, {bundle['n_test']} test molecules."
        "Features: 11 RDKit descriptors plus a 512-bit Morgan fingerprint."
        "Lower RMSE and MAE are better; higher R² is better."
    ) 
                     
    st.subheader(f"Predicted vs actual - {best_name}")
    y_te = bundle["y_te"]
    p_best = bundle["preds"][best_name]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_te, p_best, alpha=0.6)
    lo = min(y_te.min(), p_best.min()) - 0.5
    hi = max(y_te.max(), p_best.max())  + 0.5
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set_xlabel("Measured logS")
    ax.set_ylabel("Predicted logS")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    
    st.subheader("Top features (Random Forest)")
    imp = pd.DataFrame(
        {
            "Feature": ALL_COLS,
            "Importance": models["Random Forest"].feature_importances_,
        }
    )              
    top = imp.sort_values("Importance", ascending=False).head(10)
    st.bar_chart(top.set_index("Feature"))
    st.caption("Educational project. Predictions are estimates, not lab measurements.")               
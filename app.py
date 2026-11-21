import os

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
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Solubility Predictor", page_icon="🧪")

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
ALL_COLS = DESC_NAMES + [f"Bit_{i}" for i in range(FP_BITS)]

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
    """Returns (mol, descriptor dict, full feature vector) or None if invalid."""
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    d = descriptors(mol)
    bits = np.array(list(fpgen.GetFingerprint(mol)), dtype=float)
    full = np.concatenate([[d[k] for k in DESC_NAMES], bits])
    return mol, d, full


@st.cache_resource(show_spinner="Training models on the ESOL dataset...")
def train_models():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATA_FILE)
    df = pd.read_csv(path)
    df = df[["smiles", "measured log solubility in mols per litre"]]
    df.columns = ["smiles", "logS"]

    rows, targets = [], []
    for s, y in zip(df["smiles"], df["logS"]):
        out = featurize(s)
        if out is not None:
            rows.append(out[2])
            targets.append(y)

    X = pd.DataFrame(rows, columns=ALL_COLS)
    y = pd.Series(targets)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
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
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }


def solubility_class(logS):
    if logS > -1:
        return "Very soluble"
    if logS > -3:
        return "Soluble"
    if logS > -5:
        return "Poorly soluble"
    return "Practically insoluble"


bundle = train_models()
models = bundle["models"]
best_name = bundle["best_name"]
best_model = models[best_name]

st.title("🧪 Molecular Solubility Predictor")
st.write(
    "Enter a molecule as a SMILES string. Three machine learning models trained on the "
    "ESOL (Delaney) dataset predict its aqueous solubility (logS, mol/L), and the "
    f"best-performing one (**{best_name}**) gives the main result."
)

tab1, tab2, tab3 = st.tabs(
    ["🔬 Single molecule", "📄 Batch (CSV)", "📊 Model performance"]
)

# ---------------------------------------------------------------- Single molecule
with tab1:
    examples = {
        "Ethanol": "CCO",
        "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "Benzene": "c1ccccc1",
        "Naphthalene": "c1ccc2ccccc2c1",
        "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "Glucose": "OCC1OC(O)C(O)C(O)C1O",
    }
    choice = st.selectbox("Try an example", ["(type your own)"] + list(examples))
    default = examples.get(choice, "")
    smiles = st.text_input("SMILES", value=default, placeholder="e.g. CCO")

    if smiles:
        out = featurize(smiles)
        if out is None:
            st.error("That is not a valid SMILES string. Check it and try again.")
        else:
            mol, d, full = out
            x = pd.DataFrame([full], columns=ALL_COLS)
            logS = float(best_model.predict(x)[0])
            g_per_l = (10**logS) * d["MolWt"]

            c1, c2 = st.columns(2)
            with c1:
                st.image(Draw.MolToImage(mol, size=(300, 300)))
            with c2:
                st.metric("Predicted logS", f"{logS:.2f}")
                st.metric("About (g/L)", f"{g_per_l:.3g}")
                st.write(f"**{solubility_class(logS)}**")
                st.caption(f"Model: {best_name}")

            rng = bundle["ranges"]
            if not (rng.loc["min", "MolWt"] <= d["MolWt"] <= rng.loc["max", "MolWt"]):
                st.warning(
                    "This molecule's weight is outside the range the models were "
                    "trained on, so treat this prediction with extra caution."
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

                  # Batch
with tab2:
    st.write("Upload a CSV with a column named **smiles** to predict many molecules at once.")
    up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
    if up is not None:
        data = pd.read_excel(up) if up.name.lower().endswith(".xlsx") else pd.read_csv(up)
        col = next((c for c in data.columns if c.strip().lower() == "smiles"), None)
        if col is None:
            st.error("No column named 'smiles' was found in your file.")
        else:
            feats = [featurize(s) for s in data[col]]
            ok = [i for i, f in enumerate(feats) if f is not None]
            result = data.copy()
            result["Predicted logS"] = np.nan
            result["Class"] = "Invalid SMILES"
            if ok:
                Xb = pd.DataFrame([feats[i][2] for i in ok], columns=ALL_COLS)
                p = best_model.predict(Xb)
                result.loc[ok, "Predicted logS"] = np.round(p, 2)
                result.loc[ok, "Class"] = [solubility_class(v) for v in p]
            bad = len(data) - len(ok)
            st.success(f"Predicted {len(ok)} molecules.")
            if bad:
                st.warning(f"{bad} row(s) had an invalid SMILES and were skipped.")
            st.dataframe(result, hide_index=True)
            st.download_button(
                "⬇ Download results (CSV)",
                result.to_csv(index=False).encode("utf-8"),
                file_name="solubility_predictions.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------------- Performance
with tab3:
    st.subheader("Model comparison (test set)")
    st.dataframe(bundle["results"], hide_index=True)
    st.caption(
        f"{bundle['n_train']} training molecules, {bundle['n_test']} test molecules. "
        "Features: 11 RDKit descriptors plus a 512-bit Morgan fingerprint. "
        "Lower RMSE and MAE are better; higher R² is better."
    )

    st.subheader(f"Predicted vs actual — {best_name}")
    y_te = bundle["y_te"]
    p_best = bundle["preds"][best_name]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_te, p_best, alpha=0.6)
    lo = min(y_te.min(), p_best.min()) - 0.5
    hi = max(y_te.max(), p_best.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set_xlabel("Measured logS")
    ax.set_ylabel("Predicted logS")
    ax.legend()
    st.pyplot(fig)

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
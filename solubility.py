# Solubility prediction: steps 1-3
# Before running, install libraries in the VS Code terminal:
#   pip install rdkit pandas scikit-learn matplotlib

# %% Load the ESOL (Delaney) dataset
import pandas as pd

url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
df = pd.read_csv(url)
df = df[["smiles", "measured log solubility in mols per litre"]]
df.columns = ["smiles", "logS"]

print(df.shape)
print(df.head())

# %% Compute descriptors with RDKit
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, Lipinski

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    heavy = mol.GetNumHeavyAtoms()
    aromatic = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "RotBonds": Lipinski.NumRotatableBonds(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "HDonors": Lipinski.NumHDonors(mol),
        "HAcceptors": Lipinski.NumHAcceptors(mol),
        "AromaticProp": aromatic / heavy if heavy else 0,
    }

features = df["smiles"].apply(featurize)
mask = features.notnull()
X = pd.DataFrame(features[mask].tolist())
y = df.loc[mask, "logS"].reset_index(drop=True)

print(X.shape)
print(X.head())

# %% Sanity check: LogP should correlate negatively with solubility
print(pd.concat([X, y], axis=1).corr()["logS"].sort_values())

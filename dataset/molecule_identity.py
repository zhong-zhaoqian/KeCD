import csv

from rdkit import Chem


def parse_molecule(smiles):
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    return mol if mol is not None and mol.GetNumAtoms() else None


def molecule_key(mol):
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def benchmark_identities(paths):
    identities = set()
    for path in paths:
        with open(path, encoding='utf-8-sig', newline='') as source:
            rows = csv.DictReader(source)
            if 'smiles' not in (rows.fieldnames or []):
                raise ValueError(f'Expected a smiles column in {path}')
            for row in rows:
                mol = parse_molecule(row['smiles'])
                if mol is not None:
                    identities.add(molecule_key(mol))
    return identities

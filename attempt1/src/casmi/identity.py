"""
Identity management: canonical SMILES and InChIKey14.
Single source of truth for structure identity across all components.
"""
from functools import lru_cache
from typing import Optional
from rdkit import Chem


def canonical_smiles(smiles: str) -> Optional[str]:
    """Return RDKit-canonicalized SMILES, or None if invalid."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _mol_to_inchikey14(mol: Chem.Mol) -> Optional[str]:
    """Return the tautomer-canonical 14-char InChIKey block for a Mol.

    InChIKey is ``XXXXXXXXXXXXYYYYYY-ZZZ-N``; the first 14 characters encode
    the 2D connectivity (the "skeleton") and are stable across stereochemistry
    and tautomers, which is the competition's identity definition.
    """
    try:
        key = Chem.MolToInchiKey(mol)
        if not key or "-" not in key:
            return None
        return key.split("-")[0]
    except Exception:
        return None


@lru_cache(maxsize=100000)
def smiles_to_inchikey14(smiles: str) -> Optional[str]:
    """Compute tautomer-canonical InChIKey14 from SMILES. Cached."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return _mol_to_inchikey14(mol)
    except Exception:
        return None


def validate_smiles(smiles: str) -> bool:
    """Check if SMILES is valid and produces an InChIKey14."""
    return smiles_to_inchikey14(smiles) is not None


def compute_inchikey14_from_mol(mol: Chem.Mol) -> Optional[str]:
    """Compute InChIKey14 from an RDKit Mol object."""
    return _mol_to_inchikey14(mol)


def round_trip_test(smiles: str) -> bool:
    """Test SMILES -> InChIKey14 -> canonical SMILES round-trip."""
    ik14 = smiles_to_inchikey14(smiles)
    if ik14 is None:
        return False
    canon = canonical_smiles(smiles)
    if canon is None:
        return False
    ik14_2 = smiles_to_inchikey14(canon)
    return ik14 == ik14_2


def batch_smiles_to_inchikey14(smiles_list: list[str]) -> list[Optional[str]]:
    """Batch convert SMILES to InChIKey14 (uses cache)."""
    return [smiles_to_inchikey14(s) for s in smiles_list]


def batch_canonical_smiles(smiles_list: list[str]) -> list[Optional[str]]:
    """Batch canonicalize SMILES."""
    return [canonical_smiles(s) for s in smiles_list]
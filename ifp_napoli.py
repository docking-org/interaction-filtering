#!/usr/bin/env python3
"""
ifp_napoli.py -- a modern, faithful re-implementation of the napoli/LUNA
protein-ligand interaction fingerprint engine used by the old
``ifp_interactions.py`` pipeline.

Why this exists
---------------
The original engine is Python 2, depends on a vendored fork of MyBio +
OpenBabel + pymol, and re-parses and re-perceives the *entire protein for every
pose* (napoli.py line ~1000). That is why it ran at ~0.5 poses/s.

This module keeps napoli's chemistry and geometry exactly, and throws away only
the bloat:

  * Pharmacophore perception reuses LUNA's ``LUNA.fdef`` SMARTS definitions
    (MIT-licensed, ``keiserlab/LUNA``), driven by modern RDKit. The definitions
    are data, not code, so perception is faithful by construction rather than
    re-derived from element guesses.
  * Every geometric criterion and threshold is ported from
    ``mol/interaction/calc.py`` and ``mol/interaction/conf.py``, including
    jklyu's tightened H-bond distances (3.3 / 2.5 A).
  * The receptor is parsed and perceived ONCE, not once per pose.
  * Interactions of interest come from a YAML file instead of being hardcoded.

Deliberate deviations from the original, each documented at its use site:
  * Residues are identified by (chain, resnum), never by residue NAME.
    The original classified a residue with MyBio's ``is_residue()``, which
    calls Biopython's ``is_aa(resname)``. AMBER protonation names are not in
    Biopython's table -- is_aa is False for HID, HIE, ASH and CYX (though
    True for HIS, HIP, GLH) -- so such residues fall through to
    ``is_nucleotide()`` and are then discarded by the protein-ligand filter's
    ``ignore_nucl_lig=True``. They were invisible to the old engine for EVERY
    interaction type, not merely mislabelled — silently dropping catalytic
    protonated Asp/His residues and disulfide Cys residues in AMBER-prepared
    receptors.
  * ``--legacy-unsatisfied`` reproduces the original's unsatisfied-counting
    bug (it returned 0 when a pose had no H-bond at all, instead of counting
    everything as unsatisfied). Off by default.
  * Plane normals (aromatic rings, amides, dipoles) are computed by SVD rather
    than by the original's BFGS fit of ``z = a*x + b*y + c``. That model cannot
    represent a plane parallel to the z axis, so for a ring standing vertical
    in the PDB frame the fit does not converge and silently returns (0, 0, 1)
    -- a horizontal ring. See ``calc_normal``.

Note on input format: MOL2 is preferred for pi interactions. The original
pipeline converted poses to SDF with OpenBabel first, and that conversion
fails to kekulise protonated fused N-heterocycles, leaving the ring
non-aromatic and therefore invisible to every pi interaction type.

Usage
-----
    ifp_napoli.py poses.mol2 receptor.pdb config.yaml -o out.csv [-j N]
"""

import argparse
import csv
import math
import os
import sys
import time
import multiprocessing as mp
from collections import defaultdict

import numpy as np

try:
    import yaml
except ImportError:
    sys.exit("PyYAML required: pip install pyyaml")

from rdkit import Chem, RDLogger
from rdkit.Chem import ChemicalFeatures

RDLogger.DisableLog("rdApp.*")

# RDKit stops after this many matches per SMARTS pattern, silently. See
# _groups_from_mol: the fdef's catch-all 'Atom' pattern would hit this on any
# receptor with more than 1000 heavy atoms.
RDKIT_MAX_MATCHES = 1000

# Pharmacophore definitions. Prefer the MIT-licensed LUNA.fdef shipped next
# to this script so the tool is completely self-contained.
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FDEF = next(
    (p for p in (os.path.join(_HERE, "LUNA.fdef"),
                 os.path.join(_HERE, "data", "LUNA.fdef"),
                 os.path.join(_HERE, "Napoli.fdef"))
     if os.path.exists(p)),
    os.path.join(_HERE, "LUNA.fdef"))


# ═══════════════════════════════════════════════════════════════════════════
# 1. Interaction configuration -- ported verbatim from napoli's
#    mol/interaction/conf.py :: DefaultInteractionConf
# ═══════════════════════════════════════════════════════════════════════════
DEFAULT_CONF = {
    # Hydrogen bond (jklyu tightened 3.5->3.3 and 2.9->2.5)
    "max_da_dist_hb_inter": 3.3,
    "max_ha_dist_hb_inter": 2.5,
    "min_dha_ang_hb_inter": 90,
    "min_har_ang_hb_inter": 90,
    "min_dar_ang_hb_inter": 90,
    # Weak hydrogen bond
    "max_da_dist_whb_inter": 4,
    "max_ha_dist_whb_inter": 3,
    "min_dha_ang_whb_inter": 110,
    "min_har_ang_whb_inter": 90,
    "min_dar_ang_whb_inter": 90,
    # Weak hydrogen bond to aromatic rings
    "max_dc_dist_whb_inter": 4.5,
    "max_hc_dist_whb_inter": 3.5,
    "min_dhc_ang_whb_inter": 120,
    "max_disp_ang_whb_inter": 40,
    # Ionic
    "max_dist_repuls_inter": 6,
    "max_dist_attract_inter": 4,
    # Aromatic stacking
    "max_cc_dist_pi_pi_inter": 6,
    "min_dihed_ang_slope_pi_pi_inter": 30,
    "max_dihed_ang_slope_pi_pi_inter": 60,
    "min_disp_ang_offset_pi_pi_inter": 30,
    "max_disp_ang_offset_pi_pi_inter": 60,
    # Amide-aromatic stacking
    "max_cc_dist_amide_pi_inter": 4.5,
    "max_dihed_ang_amide_pi_inter": 30,
    "max_disp_ang_pi_pi_inter": 30,
    # Hydrophobic
    "max_dist_hydrop_inter": 4.5,
    "min_surf_size": 1,
    "min_inter_atom_in_surf": 1,
    # Cation-pi
    "max_dist_cation_pi_inter": 6,
    # Halogen bond
    "max_xa_dist_xbond_inter": 4,
    "max_xc_dist_xbond_inter": 4.5,
    "min_cxa_ang_xbond_inter": 120,
    "min_xar_ang_xbond_inter": 80,
    "max_disp_ang_xbond_inter": 60,
    # Chalcogen bond
    "max_ya_dist_ybond_inter": 4,
    "max_yc_dist_ybond_inter": 4.5,
    "min_rya_ang_ybond_inter": 120,
    "min_yan_ang_ybond_inter": 80,
    "max_disp_ang_ybond_inter": 60,
    # Multipolar (dipole-dipole)
    "max_ne_dist_multipolar_inter": 4,
    "min_ney_ang_multipolar_inter": 70,
    "max_ney_ang_multipolar_inter": 110,
    "max_disp_ang_multipolar_inter": 40,
    "min_an_ey_ang_ortho_multipolar_inter": 70,
    "max_an_ey_ang_ortho_multipolar_inter": 110,
    "max_an_ey_ang_para_multipolar_inter": 25,
    "min_an_ey_ang_antipara_multipolar_inter": 155,
    # Ion-multipole (ion-dipole)
    "max_id_dist_ion_multipole_inter": 4.5,
    "min_idy_ang_ion_multipole_inter": 60,
    "max_disp_ang_ion_multipole_inter": 40,
    # Proximal
    "max_dist_proximal": 6,
    "min_dist_proximal": 2,
    # Covalent / vdW
    "vdw_tolerance": 0.1,
    "vdw_clash_tolerance": 0.6,
    "boundary_cutoff": 6.2,
}

CATIONS = ("PositivelyIonizable", "PosIonizable", "Positive")
ANIONS = ("NegativelyIonizable", "NegIonizable", "Negative")

# Pauling electronegativities, for picking the partially-charged atom of a
# two-atom dipole (napoli used openbabel's table).
ELECTRONEG = {1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
              11: 0.93, 12: 1.31, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16,
              19: 0.82, 20: 1.00, 25: 1.55, 26: 1.83, 27: 1.88, 28: 1.91,
              29: 1.90, 30: 1.65, 33: 2.18, 34: 2.55, 35: 2.96, 52: 2.10,
              53: 2.66}
# Covalent and van der Waals radii (A), openbabel's values.
COVALENT_R = {1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
              11: 1.66, 12: 1.41, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02,
              19: 2.03, 20: 1.76, 25: 1.39, 26: 1.32, 27: 1.26, 28: 1.24,
              29: 1.32, 30: 1.22, 33: 1.19, 34: 1.20, 35: 1.20, 52: 1.38,
              53: 1.39}
VDW_R = {1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
         11: 2.27, 12: 1.73, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75,
         19: 2.75, 20: 2.31, 25: 2.05, 26: 2.04, 27: 2.00, 28: 1.63,
         29: 1.40, 30: 1.39, 33: 1.85, 34: 1.90, 35: 1.85, 52: 2.06,
         53: 1.98}


# ═══════════════════════════════════════════════════════════════════════════
# 2. Geometry -- ported from mol/interaction/math.py
# ═══════════════════════════════════════════════════════════════════════════
def euclidean(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def angle(v1, v2):
    """Angle between two vectors in degrees (napoli's im.angle)."""
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return 0.0
    c = float(np.dot(v1, v2)) / n
    return float(round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 3))


def to_quad1(a):
    """Fold an angle into the first quadrant (napoli's im.to_quad1)."""
    if 90 < a <= 180:
        return round(180 - a, 3)
    if 180 < a <= 270:
        return round(a - 180, 3)
    if 270 < a <= 360:
        return round(360 - a, 3)
    return round(a, 3)


def calc_normal(points):
    """
    Normal of the best-fit plane through `points`.

    napoli fitted this with scipy.optimize.minimize over the model
    z = a*x + b*y + c, then took the normal as cross([1,0,a], [0,1,b]).

    That model is a function of x and y, so it cannot represent a plane
    parallel to the z axis. For an aromatic ring standing vertical in the PDB
    frame the fit is singular: BFGS stops after ~2 iterations with
    success=False, a and b stay at 0, and the returned normal is (0, 0, 1) --
    a horizontal ring. The original never checked the convergence flag (there
    is a comment in math.py dismissing the RuntimeWarning it produced), so the
    bad normal propagated silently. Measured on chunk 001: 3 of 2243 ligand
    aromatic rings (0.13%), each wrong by ~76 degrees, with the ring atoms
    sitting ~0.95 A RMS off the "plane" the normal describes.

    An SVD of the centred coordinates is the exact least-squares plane, has no
    preferred axis, and is faster. The normal's sign is arbitrary in both
    cases, which is harmless because every consumer folds the resulting angle
    through to_quad1().
    """
    pts = np.asarray(points, dtype=float)
    centred = pts - pts.mean(axis=0)
    # Smallest singular vector == plane normal
    return np.linalg.svd(centred)[2][-1]


def _le(value, bound):
    return value <= bound


def _ge(value, bound):
    return value >= bound


class Conf:
    """napoli's is_within_boundary: an absent key means 'no constraint'."""

    def __init__(self, mapping):
        self.c = dict(mapping)

    def ok(self, value, key, func):
        if key not in self.c:
            return True
        return func(value, self.c[key])

    def get(self, key, default=0):
        return self.c.get(key, default)

    def __contains__(self, key):
        return key in self.c


# ═══════════════════════════════════════════════════════════════════════════
# 3. Atom groups
# ═══════════════════════════════════════════════════════════════════════════
class AtomGroup:
    """
    A set of atoms sharing one or more pharmacophore features -- napoli's
    AtomGroup. For H-bonds, halogen/chalcogen bonds and atom-atom contacts a
    group is a single atom; aromatic groups are whole rings; dipoles are 1-2
    atoms; charged groups may be several.
    """

    __slots__ = ("indices", "coords", "centroid", "features", "normal",
                 "nb_coords", "nb_znums", "znums", "is_ligand", "res_key",
                 "res_id", "atom_labels")

    def __init__(self, indices, coords, features, nb_coords, nb_znums, znums,
                 is_ligand, res_key, atom_labels, normal=None, res_id=None):
        self.indices = tuple(indices)
        self.coords = np.asarray(coords, dtype=float)
        self.centroid = self.coords.mean(axis=0)
        self.features = frozenset(features)
        self.nb_coords = nb_coords      # per-atom list of neighbour coords
        self.nb_znums = nb_znums        # per-atom list of neighbour atomic #s
        self.znums = znums
        self.is_ligand = is_ligand
        self.res_key = res_key          # "ASP-211" for protein, None for ligand
        self.res_id = res_id            # (chain, resnum) for protein, None for ligand
        self.atom_labels = atom_labels
        self.normal = normal

    @property
    def n_atoms(self):
        return len(self.indices)

    def h_coords(self, i=0):
        """Coordinates of hydrogens covalently bound to atom i of the group."""
        return [c for c, z in zip(self.nb_coords[i], self.nb_znums[i]) if z == 1]

    def heavy_nb_coords(self, i=0):
        """Coordinates of heavy atoms covalently bound to atom i."""
        return [c for c, z in zip(self.nb_coords[i], self.nb_znums[i]) if z != 1]

    def nb_count(self, i=0):
        return len(self.nb_znums[i])


def _sanitize_receptor_mol(mol):
    """
    Sanitize a receptor molecule or fragment, falling back to relaxed
    sanitization (skipping valence-property checks, and kekulization if needed)
    when PDB protonation/proximity-bonding artifacts trigger strict valence
    errors (e.g., stray hydrogens or uncharged protonated N/O atoms in
    AMBER/DOCK receptor PDBs).
    """
    try:
        Chem.SanitizeMol(mol)
        return True
    except Exception:
        pass
    mol.UpdatePropertyCache(strict=False)
    for drop in (
        Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        Chem.SanitizeFlags.SANITIZE_PROPERTIES | Chem.SanitizeFlags.SANITIZE_KEKULIZE,
    ):
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ drop)
            return False
        except Exception:
            continue
    Chem.FastFindRings(mol)
    return False


def _groups_from_mol(mol, factory, is_ligand, res_meta_fn):
    """
    Run napoli's feature definitions over `mol` and build AtomGroups.

    Atoms carrying the same feature family and the same atom id set form one
    group, exactly as napoli's AtomGroupPerceiver does: features are keyed by
    their atom id tuple, and all families matching that tuple are merged.

    RDKit's SMARTS matching stops at RDKIT_MAX_MATCHES (1000) hits per pattern
    and gives no indication that it truncated. LUNA.fdef's `AtomGroup [!#1]`
    is a catch-all that matches EVERY heavy atom, so any molecule with more
    than 1000 of them silently loses the 'Atom' family on every atom past the
    limit -- and with it Van der Waals, atom overlap and proximal, which are
    all Atom x Atom interactions. The 'Atom' family is assigned directly here
    instead of via SMARTS.

    For receptors, perception is run independently on each disconnected
    component (`Chem.GetMolFrags`). Because no SMARTS pattern can span
    disconnected components, this is mathematically identical to perceiving the
    combined molecule, avoids cross-fragment RDKIT_MAX_MATCHES truncation, and
    is ~15-20x faster on typical binding-site selections.
    """
    pos = mol.GetConformer().GetPositions()
    by_ids = defaultdict(set)
    truncated = set()

    if is_ligand:
        fam_counts = defaultdict(int)
        for feat in factory.GetFeaturesForMol(mol):
            fam = feat.GetFamily()
            by_ids[tuple(sorted(feat.GetAtomIds()))].add(fam)
            fam_counts[fam] += 1
        truncated.update(f for f, n in fam_counts.items()
                         if f != "Atom" and n >= RDKIT_MAX_MATCHES)
    else:
        frag_mols = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        frag_maps = Chem.GetMolFrags(mol, asMols=False)
        for fm, amap in zip(frag_mols, frag_maps):
            if fm is None:
                continue
            _sanitize_receptor_mol(fm)
            fam_counts = defaultdict(int)
            for feat in factory.GetFeaturesForMol(fm):
                fam = feat.GetFamily()
                orig_ids = tuple(sorted(amap[i] for i in feat.GetAtomIds()))
                by_ids[orig_ids].add(fam)
                fam_counts[fam] += 1
            truncated.update(f for f, n in fam_counts.items()
                             if f != "Atom" and n >= RDKIT_MAX_MATCHES)

    # 'Atom' is [!#1]: every heavy atom, no SMARTS needed.
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            by_ids[(atom.GetIdx(),)].add("Atom")

    if truncated:
        sys.stderr.write(
            f"WARNING: RDKit returned {RDKIT_MAX_MATCHES} matches (its limit) "
            f"for feature families {sorted(truncated)}; perception may be truncated.\n")

    groups = []
    for ids, families in by_ids.items():
        coords = [pos[i] for i in ids]
        nb_coords, nb_znums, znums, labels = [], [], [], []
        for i in ids:
            atom = mol.GetAtomWithIdx(i)
            znums.append(atom.GetAtomicNum())
            ncs, nzs = [], []
            for nb in atom.GetNeighbors():
                ncs.append(pos[nb.GetIdx()])
                nzs.append(nb.GetAtomicNum())
            nb_coords.append(ncs)
            nb_znums.append(nzs)
            labels.append(_atom_label(mol, i))

        normal = None
        if ("Aromatic" in families or "Amide" in families) and len(ids) >= 3:
            normal = calc_normal(coords)

        res_key, res_id = res_meta_fn(mol, ids)
        groups.append(AtomGroup(ids, coords, families, nb_coords, nb_znums,
                                znums, is_ligand, res_key, labels, normal,
                                res_id=res_id))
    return groups


def _atom_label(mol, idx):
    ri = mol.GetAtomWithIdx(idx).GetPDBResidueInfo()
    if ri is None:
        return str(idx)
    return f"{ri.GetResidueName().strip()}-{ri.GetResidueNumber()}/{ri.GetName().strip()}"


# ═══════════════════════════════════════════════════════════════════════════
# 4. Interaction calculators -- faithful ports of mol/interaction/calc.py
# ═══════════════════════════════════════════════════════════════════════════
class Calculator:
    """
    Port of napoli's InteractionCalculator.

    Defaults match the production driver: add_non_cov=True, add_atom_atom=True,
    add_proximal=False, strict_donor_rules=True.
    """

    def __init__(self, conf, strict_donor_rules=True, add_non_cov=True,
                 add_atom_atom=True, add_proximal=False):
        self.conf = conf
        self.strict = strict_donor_rules
        self.add_non_cov = add_non_cov
        self.add_atom_atom = add_atom_atom
        self.add_proximal = add_proximal
        self._table = self._build_table()

    # ---- helpers -------------------------------------------------------
    def _hb_core(self, donor, acceptor, keys, label):
        """
        Shared D-H...A-R engine for strong and weak hydrogen bonds.

        `keys` names the four conf entries (da_dist, ha_dist, dha_ang, har_ang,
        dar_ang). The branching replicates napoli exactly, including the
        strict_donor_rules behaviour: when strict is on, a donor carrying no
        explicit hydrogen can never form a bond, because the loop below has
        nothing to iterate over. That is why an H-less receptor never donates.
        """
        c = self.conf
        da = euclidean(donor.centroid, acceptor.centroid)
        if not (c.ok(da, "boundary_cutoff", _le) and c.ok(da, keys["da"], _le)):
            return []

        h_coords = donor.h_coords(0)
        r_coords = acceptor.heavy_nb_coords(0)
        out = []

        if (not self.strict) and (len(h_coords) == 0
                                  or len(h_coords) == donor.nb_count(0)):
            # Hydrogen position unknowable: assume it sits 1 A along D->A.
            ha = da - 1
            if not c.ok(ha, keys["ha"], _le):
                return []
            if not r_coords:
                return [label]
            ad = donor.centroid - acceptor.centroid
            lowest_dar = min(angle(ad, r - acceptor.centroid) for r in r_coords)
            if c.ok(lowest_dar, keys["dar"], _ge):
                out.append(label)
            return out

        for h in h_coords:
            ha = euclidean(h, acceptor.centroid)
            dha = angle(donor.centroid - h, acceptor.centroid - h)
            if not (c.ok(ha, keys["ha"], _le) and c.ok(dha, keys["dha"], _ge)):
                continue
            if not r_coords:
                out.append(label)
                continue
            ah = h - acceptor.centroid
            ad = donor.centroid - acceptor.centroid
            lowest_har = min(angle(ah, r - acceptor.centroid) for r in r_coords)
            lowest_dar = min(angle(ad, r - acceptor.centroid) for r in r_coords)
            if (c.ok(lowest_har, keys["har"], _ge)
                    and c.ok(lowest_dar, keys["dar"], _ge)):
                out.append(label)
        return out

    # ---- hydrogen bonds ------------------------------------------------
    def hbond(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if g1.n_atoms != 1 or g2.n_atoms != 1:
            return []
        donor, acceptor = (g2, g1) if (f1 == "Acceptor" and f2 == "Donor") else (g1, g2)
        return self._hb_core(donor, acceptor,
                             {"da": "max_da_dist_hb_inter",
                              "ha": "max_ha_dist_hb_inter",
                              "dha": "min_dha_ang_hb_inter",
                              "har": "min_har_ang_hb_inter",
                              "dar": "min_dar_ang_hb_inter"},
                             "Hydrogen bond")

    def weak_hbond(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if g1.n_atoms != 1 or g2.n_atoms != 1:
            return []
        if f1 in ("Acceptor", "WeakAcceptor") and f2 == "WeakDonor":
            donor, acceptor = g2, g1
        elif f1 == "WeakDonor" and f2 in ("Acceptor", "WeakAcceptor"):
            donor, acceptor = g1, g2
        else:
            return []
        return self._hb_core(donor, acceptor,
                             {"da": "max_da_dist_whb_inter",
                              "ha": "max_ha_dist_whb_inter",
                              "dha": "min_dha_ang_whb_inter",
                              "har": "min_har_ang_whb_inter",
                              "dar": "min_dar_ang_whb_inter"},
                             "Weak hydrogen bond")

    def hbond_pi(self, g1, g2, f1, f2):
        """D-H...pi, where the acceptor is an aromatic ring centroid."""
        if not self.add_non_cov:
            return []
        if f1 == "Aromatic" and f2 in ("Donor", "WeakDonor"):
            ring, donor = g1, g2
        elif f2 == "Aromatic" and f1 in ("Donor", "WeakDonor"):
            ring, donor = g2, g1
        else:
            return []
        if donor.n_atoms != 1 or ring.normal is None:
            return []

        c = self.conf
        dc = euclidean(donor.centroid, ring.centroid)
        if not (c.ok(dc, "boundary_cutoff", _le)
                and c.ok(dc, "max_dc_dist_whb_inter", _le)):
            return []

        h_coords = donor.h_coords(0)
        if (not self.strict) and (len(h_coords) == 0
                                  or len(h_coords) == donor.nb_count(0)):
            if not c.ok(dc - 1, "max_hc_dist_whb_inter", _le):
                return []
            disp = to_quad1(angle(ring.normal, donor.centroid - ring.centroid))
            return ["Weak hydrogen bond pi"] if c.ok(disp, "max_disp_ang_whb_inter", _le) else []

        out = []
        for h in h_coords:
            hc = euclidean(h, ring.centroid)
            dhc = angle(donor.centroid - h, ring.centroid - h)
            if not (c.ok(hc, "max_hc_dist_whb_inter", _le)
                    and c.ok(dhc, "min_dhc_ang_whb_inter", _ge)):
                continue
            disp = to_quad1(angle(ring.normal, donor.centroid - ring.centroid))
            if c.ok(disp, "max_disp_ang_whb_inter", _le):
                out.append("Weak hydrogen bond pi")
        return out

    # ---- halogen / chalcogen -------------------------------------------
    @staticmethod
    def _chalcogen_r_coords(donor):
        """
        Heavy neighbours defining the sigma-hole axis for a chalcogen donor.
        Matches napoli/LUNA and Beno et al. (2015): all heavy neighbours are
        considered, except in isothiazoles (N-S-C, heavy neighbours {C, N})
        where only the single sigma-hole opposite N is evaluated (C is ignored).
        """
        heavy = [(co, z) for co, z in zip(donor.nb_coords[0], donor.nb_znums[0])
                 if z != 1]
        elems = sorted(z for _, z in heavy)
        ignore_c = (elems == [6, 7])
        return [co for co, z in heavy if not (ignore_c and z == 6)]

    def _sigma_hole(self, donor, acceptor, r_donor, keys, label):
        """
        Shared engine for halogen (C-X...A-R) and chalcogen (R-Y...A-N) bonds.
        `r_donor` is the list of neighbour coordinates defining the sigma-hole
        axis on `donor`.
        """
        c = self.conf
        ya = euclidean(donor.centroid, acceptor.centroid)
        if not (c.ok(ya, "boundary_cutoff", _le) and c.ok(ya, keys["ya"], _le)):
            return []

        ya_vect = acceptor.centroid - donor.centroid
        acc_r = acceptor.heavy_nb_coords(0)

        out = []
        for rc in r_donor:
            rya = angle(rc - donor.centroid, ya_vect)
            if not c.ok(rya, keys["rya"], _ge):
                continue
            if not acc_r:
                out.append(label)
                continue
            ay = donor.centroid - acceptor.centroid
            lowest = min(angle(ay, r - acceptor.centroid) for r in acc_r)
            if c.ok(lowest, keys["yan"], _ge):
                out.append(label)
        return out

    def xbond(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if g1.n_atoms != 1 or g2.n_atoms != 1:
            return []
        donor, acceptor = (g2, g1) if (f1 == "Acceptor" and f2 == "HalogenDonor") else (g1, g2)
        r_donor = [co for co, z in zip(donor.nb_coords[0], donor.nb_znums[0]) if z == 6]
        return self._sigma_hole(donor, acceptor, r_donor,
                                {"ya": "max_xa_dist_xbond_inter",
                                 "rya": "min_cxa_ang_xbond_inter",
                                 "yan": "min_xar_ang_xbond_inter"},
                                "Halogen bond")

    def chalc_bond(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if g1.n_atoms != 1 or g2.n_atoms != 1:
            return []
        donor, acceptor = (g2, g1) if (f1 in ("Acceptor", "WeakAcceptor")
                                       and f2 == "ChalcogenDonor") else (g1, g2)
        return self._sigma_hole(donor, acceptor, self._chalcogen_r_coords(donor),
                                {"ya": "max_ya_dist_ybond_inter",
                                 "rya": "min_rya_ang_ybond_inter",
                                 "yan": "min_yan_ang_ybond_inter"},
                                "Chalcogen bond")

    def _sigma_hole_pi(self, donor, ring, r_donor, keys, label):
        c = self.conf
        if ring.normal is None:
            return []
        xa = euclidean(donor.centroid, ring.centroid)
        if not (c.ok(xa, "boundary_cutoff", _le) and c.ok(xa, keys["yc"], _le)):
            return []
        disp = to_quad1(angle(ring.normal, donor.centroid - ring.centroid))
        if not c.ok(disp, keys["disp"], _le):
            return []
        xa_vect = ring.centroid - donor.centroid
        out = []
        for co in r_donor:
            if c.ok(angle(co - donor.centroid, xa_vect), keys["rya"], _ge):
                out.append(label)
        return out

    def xbond_pi(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        donor, ring = (g2, g1) if (f1 == "Aromatic" and f2 == "HalogenDonor") else (g1, g2)
        r_donor = [co for co, z in zip(donor.nb_coords[0], donor.nb_znums[0]) if z == 6]
        return self._sigma_hole_pi(donor, ring, r_donor,
                                   {"yc": "max_xc_dist_xbond_inter",
                                    "rya": "min_cxa_ang_xbond_inter",
                                    "disp": "max_disp_ang_xbond_inter"},
                                   "Halogen-pi")

    def chalc_bond_pi(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        donor, ring = (g2, g1) if (f1 == "Aromatic" and f2 == "ChalcogenDonor") else (g1, g2)
        return self._sigma_hole_pi(donor, ring, self._chalcogen_r_coords(donor),
                                   {"yc": "max_yc_dist_ybond_inter",
                                    "rya": "min_rya_ang_ybond_inter",
                                    "disp": "max_disp_ang_ybond_inter"},
                                   "Chalcogen-pi")

    # ---- stackings -----------------------------------------------------
    def pi_pi(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if g1.normal is None or g2.normal is None:
            return []
        c = self.conf
        cc = euclidean(g1.centroid, g2.centroid)
        if not (c.ok(cc, "boundary_cutoff", _le)
                and c.ok(cc, "max_cc_dist_pi_pi_inter", _le)):
            return []

        dihedral = to_quad1(angle(g1.normal, g2.normal))
        min_disp = float("inf")
        for a, b in ((g1, g2), (g2, g1)):
            disp = to_quad1(angle(a.normal, b.centroid - a.centroid))
            min_disp = min(min_disp, disp)

        keys = ["min_dihed_ang_slope_pi_pi_inter", "max_dihed_ang_slope_pi_pi_inter",
                "min_disp_ang_offset_pi_pi_inter", "max_disp_ang_offset_pi_pi_inter"]
        if any(k not in c for k in keys):
            return ["Pi-stacking"]

        if c.ok(min_disp, "min_disp_ang_offset_pi_pi_inter", _le):
            prefix = ("Face-to-face", "Face-to-edge", "Face-to-slope")
        elif c.ok(min_disp, "max_disp_ang_offset_pi_pi_inter", _ge):
            prefix = ("Edge-to-edge", "Edge-to-face", "Edge-to-slope")
        else:
            prefix = ("Displaced face-to-face", "Displaced face-to-edge",
                      "Displaced face-to-slope")

        if c.ok(dihedral, "min_dihed_ang_slope_pi_pi_inter", _le):
            name = prefix[0]
        elif c.ok(dihedral, "max_dihed_ang_slope_pi_pi_inter", _ge):
            name = prefix[1]
        else:
            name = prefix[2]
        return [f"{name} pi-stacking"]

    def amide_pi(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if f1 == "Aromatic" and f2 == "Amide":
            ring, amide = g1, g2
        elif f2 == "Aromatic" and f1 == "Amide":
            ring, amide = g2, g1
        else:
            return []
        if ring.normal is None or amide.normal is None:
            return []
        c = self.conf
        cc = euclidean(ring.centroid, amide.centroid)
        if not (c.ok(cc, "boundary_cutoff", _le)
                and c.ok(cc, "max_cc_dist_amide_pi_inter", _le)):
            return []
        dihedral = to_quad1(angle(ring.normal, amide.normal))
        disp = to_quad1(angle(ring.normal, amide.centroid - ring.centroid))
        if (c.ok(dihedral, "max_dihed_ang_amide_pi_inter", _le)
                and c.ok(disp, "max_disp_ang_pi_pi_inter", _le)):
            return ["Amide-aromatic stacking"]
        return []

    def cation_pi(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        c = self.conf
        cc = euclidean(g1.centroid, g2.centroid)
        if (c.ok(cc, "boundary_cutoff", _le)
                and c.ok(cc, "max_dist_cation_pi_inter", _le)):
            return ["Cation-pi"]
        return []

    # ---- electrostatics ------------------------------------------------
    def ionic(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        c = self.conf
        cc = euclidean(g1.centroid, g2.centroid)
        if (c.ok(cc, "boundary_cutoff", _le)
                and c.ok(cc, "max_dist_attract_inter", _le)):
            return ["Ionic"]
        return []

    def repulsive(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        c = self.conf
        cc = euclidean(g1.centroid, g2.centroid)
        if (c.ok(cc, "boundary_cutoff", _le)
                and c.ok(cc, "max_dist_repuls_inter", _le)):
            return ["Repulsive"]
        return []

    # ---- hydrophobic ---------------------------------------------------
    def hydrop(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        c = self.conf
        if not (c.ok(g1.n_atoms, "min_surf_size", _ge)
                and c.ok(g2.n_atoms, "min_surf_size", _ge)):
            return []
        surf1, surf2 = set(), set()
        min_cc = float("inf")
        for i, a in enumerate(g1.coords):
            for j, b in enumerate(g2.coords):
                d = euclidean(a, b)
                if c.ok(d, "max_dist_hydrop_inter", _le):
                    surf1.add(i)
                    surf2.add(j)
                    min_cc = min(min_cc, d)
        if not (c.ok(len(surf1), "min_inter_atom_in_surf", _ge)
                and c.ok(len(surf2), "min_inter_atom_in_surf", _ge)):
            return []
        if (c.ok(min_cc, "boundary_cutoff", _le)
                and c.ok(min_cc, "max_dist_hydrop_inter", _le)):
            return ["Hydrophobic"]
        return []

    # ---- dipoles -------------------------------------------------------
    @staticmethod
    def _partial_atom(grp, dipole_type):
        """Pick the partially-charged atom of a 1- or 2-atom dipole."""
        if grp.n_atoms != 2:
            return 0
        e0 = ELECTRONEG.get(grp.znums[0], 0)
        e1 = ELECTRONEG.get(grp.znums[1], 0)
        if dipole_type == "Nucleophile":
            return 0 if e0 > e1 else 1
        return 0 if e0 < e1 else 1

    def ion_multipole(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if f1 == "Nucleophile" and f2 in CATIONS:
            dip, dtype, ion, itype = g1, "Nucleophile", g2, "Cation"
        elif f1 in CATIONS and f2 == "Nucleophile":
            dip, dtype, ion, itype = g2, "Nucleophile", g1, "Cation"
        elif f1 == "Electrophile" and f2 in ANIONS:
            dip, dtype, ion, itype = g1, "Electrophile", g2, "Anion"
        elif f1 in ANIONS and f2 == "Electrophile":
            dip, dtype, ion, itype = g2, "Electrophile", g1, "Anion"
        elif f1 == "Nucleophile" and f2 in ANIONS:
            dip, dtype, ion, itype = g1, "Nucleophile", g2, "Anion"
        elif f1 in ANIONS and f2 == "Nucleophile":
            dip, dtype, ion, itype = g2, "Nucleophile", g1, "Anion"
        elif f1 == "Electrophile" and f2 in CATIONS:
            dip, dtype, ion, itype = g1, "Electrophile", g2, "Cation"
        elif f1 in CATIONS and f2 == "Electrophile":
            dip, dtype, ion, itype = g2, "Electrophile", g1, "Cation"
        else:
            return []

        c = self.conf
        pi = self._partial_atom(dip, dtype)
        pcoord = dip.coords[pi]
        idist = euclidean(pcoord, ion.centroid)
        if not (c.ok(idist, "boundary_cutoff", _le)
                and c.ok(idist, "max_id_dist_ion_multipole_inter", _le)):
            return []

        di_vect = ion.centroid - pcoord
        idy = -1
        if dip.n_atoms == 2:
            y = dip.coords[1 - pi]
            idy = angle(di_vect, y - pcoord)
        if not (dip.n_atoms == 1
                or c.ok(idy, "min_idy_ang_ion_multipole_inter", _ge)):
            return []

        nbs = dip.heavy_nb_coords(pi)
        if len(nbs) > 1:
            normal = calc_normal(nbs + [pcoord])
            disp = to_quad1(angle(normal, di_vect))
            if not c.ok(disp, "max_disp_ang_ion_multipole_inter", _le):
                return []

        return {("Nucleophile", "Cation"): ["Cation-nucleophile"],
                ("Nucleophile", "Anion"): ["Unfavorable anion-nucleophile"],
                ("Electrophile", "Anion"): ["Anion-electrophile"],
                ("Electrophile", "Cation"): ["Unfavorable cation-electrophile"],
                }.get((dtype, itype), [])

    def multipolar(self, g1, g2, f1, f2):
        if not self.add_non_cov:
            return []
        if f1 == "Nucleophile" and f2 == "Electrophile":
            d1, t1, d2, t2 = g1, f1, g2, f2
        elif f2 == "Nucleophile" and f1 == "Electrophile":
            d1, t1, d2, t2 = g2, f2, g1, f1
        elif f1 == f2 and f1 in ("Nucleophile", "Electrophile"):
            # Unfavourable: prefer the 1-atom group as the reference dipole.
            if g1.n_atoms == 1 and g2.n_atoms == 2:
                d1, t1, d2, t2 = g2, f2, g1, f1
            else:
                d1, t1, d2, t2 = g1, f1, g2, f2
        else:
            return []
        if d1.n_atoms > 2 or d2.n_atoms > 2:
            return []

        c = self.conf
        i1 = self._partial_atom(d1, t1)
        i2 = self._partial_atom(d2, t2)
        ne = euclidean(d1.coords[i1], d2.coords[i2])
        if not (c.ok(ne, "boundary_cutoff", _le)
                and c.ok(ne, "max_ne_dist_multipolar_inter", _le)):
            return []

        unfavourable = (t1 == t2)
        generic = ("Multipolar" if not unfavourable
                   else f"Unfavorable {t1.lower()}-{t2.lower()}")

        if d2.n_atoms == 1:
            return [generic]

        combos = [(d1, i1, t1, d2, i2, t2)]
        if unfavourable:
            combos.append((d2, i2, t2, d1, i1, t1))

        out = []
        for a1, ai1, at1, a2, ai2, at2 in combos:
            if a2.n_atoms != 2:
                continue
            n_coord = a1.coords[ai1]
            e_coord = a2.coords[ai2]
            y_coord = a2.coords[1 - ai2]
            en = n_coord - e_coord
            ey = y_coord - e_coord
            ney = angle(en, ey)
            if not (c.ok(ney, "min_ney_ang_multipolar_inter", _ge)
                    and c.ok(ney, "max_ney_ang_multipolar_inter", _le)):
                continue
            nbs = a2.heavy_nb_coords(ai2)
            normal = calc_normal(nbs + [e_coord]) if len(nbs) >= 2 else None
            if normal is not None:
                disp = to_quad1(angle(normal, en))
                if not c.ok(disp, "max_disp_ang_multipolar_inter", _le):
                    continue
            if a1.n_atoms != 2:
                out.append(generic)
                continue
            a_coord = a1.coords[1 - ai1]
            an_ey = angle(n_coord - a_coord, ey)
            if unfavourable:
                out.append(f"Unfavorable {at1.lower()}-{at2.lower()}")
            elif c.ok(an_ey, "max_an_ey_ang_para_multipolar_inter", _le):
                out.append("Parallel multipolar")
            elif c.ok(an_ey, "min_an_ey_ang_antipara_multipolar_inter", _ge):
                out.append("Antiparallel multipolar")
            elif (c.ok(an_ey, "min_an_ey_ang_ortho_multipolar_inter", _ge)
                  and c.ok(an_ey, "max_an_ey_ang_ortho_multipolar_inter", _le)):
                out.append("Orthogonal multipolar")
            else:
                out.append("Tilted multipolar")
        return out

    # ---- atom-atom -----------------------------------------------------
    def atom_atom(self, g1, g2, f1, f2):
        if not self.add_atom_atom:
            return []
        c = self.conf
        d = euclidean(g1.centroid, g2.centroid)
        z1, z2 = g1.znums[0], g2.znums[0]
        cov = COVALENT_R.get(z1, 1.0) + COVALENT_R.get(z2, 1.0)
        if d <= cov:
            # Inter-molecular, so a covalent bond is impossible: overlap.
            return ["Atom overlap"]
        vdw = VDW_R.get(z1, 1.7) + VDW_R.get(z2, 1.7)
        if (vdw - d) >= c.get("vdw_clash_tolerance", 0):
            return ["Van der Waals clash"]
        if d <= vdw + c.get("vdw_tolerance", 0):
            return ["Van der Waals"]
        return []

    def proximal(self, g1, g2, f1, f2):
        if not self.add_proximal:
            return []
        c = self.conf
        d = euclidean(g1.centroid, g2.centroid)
        if (c.ok(d, "min_dist_proximal", _ge) and c.ok(d, "max_dist_proximal", _le)):
            return ["Proximal"]
        return []

    # ---- dispatch ------------------------------------------------------
    def _build_table(self):
        """napoli's _default_functions(), keyed on unordered feature pairs."""
        t = {
            ("Hydrophobic", "Hydrophobic"): [self.hydrop],
            ("Hydrophobe", "Hydrophobe"): [self.hydrop],
            ("Donor", "Acceptor"): [self.hbond],
            ("WeakDonor", "Acceptor"): [self.weak_hbond],
            ("WeakDonor", "WeakAcceptor"): [self.weak_hbond],
            ("Donor", "Aromatic"): [self.hbond_pi],
            ("WeakDonor", "Aromatic"): [self.hbond_pi],
            ("HalogenDonor", "Acceptor"): [self.xbond],
            ("HalogenDonor", "Aromatic"): [self.xbond_pi],
            ("ChalcogenDonor", "Acceptor"): [self.chalc_bond],
            ("ChalcogenDonor", "WeakAcceptor"): [self.chalc_bond],
            ("ChalcogenDonor", "Aromatic"): [self.chalc_bond_pi],
            ("Aromatic", "Aromatic"): [self.pi_pi],
            ("Amide", "Aromatic"): [self.amide_pi],
            ("Nucleophile", "Electrophile"): [self.multipolar],
            ("Nucleophile", "Nucleophile"): [self.multipolar],
            ("Electrophile", "Electrophile"): [self.multipolar],
            ("Atom", "Atom"): [self.atom_atom, self.proximal],
        }
        for cat in CATIONS:
            t[("Aromatic", cat)] = [self.cation_pi]
            t[(cat, cat)] = [self.repulsive]
            t[("Nucleophile", cat)] = [self.ion_multipole]
            t[("Electrophile", cat)] = [self.ion_multipole]
        for an in ANIONS:
            t[(an, an)] = [self.repulsive]
            t[("Nucleophile", an)] = [self.ion_multipole]
            t[("Electrophile", an)] = [self.ion_multipole]
        for an, cat in zip(ANIONS, CATIONS):
            t[(an, cat)] = [self.ionic]
        return {frozenset(k): v for k, v in t.items()}

    def table(self):
        return self._table


# ═══════════════════════════════════════════════════════════════════════════
# 5. Perception
# ═══════════════════════════════════════════════════════════════════════════
def _parse_res_spec(spec):
    """Parse 'A:13' -> ('A', 13) or '13' -> (None, 13)."""
    chain, sep, num = str(spec).rpartition(":")
    return (chain.strip() if sep else None), int(num)


def make_prot_res_meta(canon_name):
    """
    Build a labeller producing (res_key, res_id) where res_id is
    (chain, resnum) and res_key is "RESNAME-RESNUM" using the majority-vote
    canonical residue name for that (chain, resnum).

    Some AMBER-prepared PDBs carry a protonation alias (e.g. ASH) on one atom
    of a residue and the standard name (ASP) on the remaining atoms; keying
    per atom splits it into two half-residues, so its sidechain could be filed
    under a label no column ever matches.
    """
    def _meta(mol, ids):
        ri = mol.GetAtomWithIdx(ids[0]).GetPDBResidueInfo()
        if ri is None:
            return None, None
        chain = ri.GetChainId().strip()
        num = ri.GetResidueNumber()
        rid = (chain, num)
        name = canon_name.get(rid, ri.GetResidueName().strip())
        return f"{name}-{num}", rid
    return _meta


def _lig_res_meta(mol, ids):
    return None, None


def build_factory(fdef):
    return ChemicalFeatures.BuildFeatureFactory(fdef)


def scan_pocket_residues(poses_path, pdb_path, cutoff, max_poses=200):
    """
    Fast coordinate-only scan of the first `max_poses` docked poses against
    `pdb_path` to find all binding-site `(chain, resnum)` residues within
    `cutoff` A. This ensures `#_unstatisfied_donors` / `#_unstatisfied_acceptors`
    see the whole binding pocket even when `interactions:` lists only a few
    residues (or is empty).
    """
    if max_poses <= 0:
        return set()
    p_res, p_xyz = [], []
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ENDMDL") and p_xyz:
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if len(line) < 54 or line[16] not in (" ", "A", "1"):
                continue
            try:
                rn = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            p_res.append((line[21].strip(), rn))
            p_xyz.append((x, y, z))
    if not p_xyz:
        return set()

    is_sdf = poses_path.lower().endswith((".sdf", ".sd"))
    reader = sdf_blocks(poses_path) if is_sdf else mol2_blocks(poses_path)
    lig_xyz = []
    for i, item in enumerate(reader):
        if i >= max_poses:
            break
        if is_sdf:
            molblock = item[2]
            lines = molblock.splitlines()
            if len(lines) > 3 and "V3000" not in lines[3]:
                try:
                    na = int(lines[3][:3])
                    for al in lines[4:4 + na]:
                        lig_xyz.append((float(al[0:10]), float(al[10:20]),
                                        float(al[20:30])))
                    continue
                except (ValueError, IndexError):
                    pass
            m = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=False)
            if m is not None and m.GetNumConformers():
                lig_xyz.extend(m.GetConformer().GetPositions().tolist())
        else:
            in_atom = False
            for line in item.splitlines():
                if line.startswith("@<TRIPOS>ATOM"):
                    in_atom = True
                    continue
                if line.startswith("@<TRIPOS>"):
                    in_atom = False
                    continue
                if in_atom:
                    parts = line.split()
                    if len(parts) >= 6:
                        try:
                            lig_xyz.append((float(parts[2]), float(parts[3]),
                                            float(parts[4])))
                        except ValueError:
                            pass
    if not lig_xyz:
        return set()

    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(p_xyz, dtype=float))
    found = set()
    for idxs in tree.query_ball_point(np.asarray(lig_xyz, dtype=float), cutoff):
        for idx in idxs:
            found.add(p_res[idx])
    return found


def load_receptor(pdb_path, keep_resids, factory, context=1):
    """
    Parse and perceive the receptor ONCE.

    `keep_resids` is a collection of `(chain, resnum)` pairs where `chain` may
    be `None` (match any chain) or a chain ID string (`""` for blank chain,
    `"A"`, ...). Only binding-site residues are perceived, which is what napoli
    did per pose (`perceive_atom_groups(nb_compounds)`); `context` extends the
    selection by +/-N residues in sequence within the same chain so peptide
    bonds at the edge of the selection still perceive correctly.
    """
    # Exact (chain, num) requests and chain-wildcard num requests.
    wanted_exact = set()
    wanted_any_chain = set()
    for ch, rn in keep_resids:
        for d in range(-context, context + 1):
            if ch is None:
                wanted_any_chain.add(rn + d)
            else:
                wanted_exact.add((ch, rn + d))

    lines, kept = [], set()
    name_votes = defaultdict(lambda: defaultdict(int))
    seen_atom = False
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ENDMDL") and seen_atom:
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            seen_atom = True
            if len(line) < 26 or line[16] not in (" ", "A", "1"):
                continue
            try:
                rn = int(line[22:26])
            except ValueError:
                continue
            ch = line[21].strip()
            rid = (ch, rn)
            name_votes[rid][line[17:20].strip()] += 1
            if rid in wanted_exact or rn in wanted_any_chain:
                lines.append(line if line.endswith("\n") else line + "\n")
                kept.add(rid)

    # Majority residue name per (chain, resnum) (see make_prot_res_meta).
    canon_name = {rid: max(v.items(), key=lambda kv: kv[1])[0]
                  for rid, v in name_votes.items()}

    if not lines:
        return None, [], kept, canon_name

    pdb_block = "".join(lines) + "END\n"
    mol = Chem.MolFromPDBBlock(pdb_block, removeHs=False,
                               sanitize=True, proximityBonding=True)
    if mol is None:
        # Strict PDB sanitization failed (commonly caused by a stray hydrogen,
        # uncharged protonated N/O, or close-contact proximity bond on one
        # residue). Re-parse with sanitize=False so we can report the exact
        # offending atom(s) and continue with relaxed sanitization.
        mol = Chem.MolFromPDBBlock(pdb_block, removeHs=False,
                                   sanitize=False, proximityBonding=True)
        if mol is None:
            RDLogger.EnableLog("rdApp.error")
            Chem.MolFromPDBBlock(pdb_block, removeHs=False,
                                 sanitize=False, proximityBonding=True)
            RDLogger.DisableLog("rdApp.*")
            raise SystemExit(
                f"Could not build a molecule from {pdb_path} "
                f"(even with sanitize=False; {len(lines)} ATOM/HETATM lines)")
        bad = []
        for atom in mol.GetAtoms():
            try:
                atom.UpdatePropertyCache(strict=True)
            except Exception as exc:
                ri = atom.GetPDBResidueInfo()
                tag = (f"{ri.GetResidueName().strip()}-{ri.GetResidueNumber()}"
                       f"/{ri.GetName().strip()}" if ri else f"atom#{atom.GetIdx()}")
                bad.append(f"{tag} ({exc})")
        _sanitize_receptor_mol(mol)
        if bad:
            sys.stderr.write(
                f"WARNING: strict RDKit sanitization failed on {pdb_path} "
                f"({len(bad)} atom(s): {', '.join(bad[:5])}"
                + (" ..." if len(bad) > 5 else "")
                + "); continuing with relaxed sanitization.\n")
        else:
            sys.stderr.write(
                f"WARNING: strict RDKit sanitization failed on {pdb_path}; "
                f"continuing with relaxed sanitization.\n")
    groups = _groups_from_mol(mol, factory, False,
                              make_prot_res_meta(canon_name))
    return mol, groups, kept, canon_name


def ligand_from_mol2(block_text):
    """Build an RDKit ligand from one DOCK MOL2 block."""
    txt = "".join(l for l in block_text.splitlines(keepends=True)
                  if not l.startswith("##########"))
    return Chem.MolFromMol2Block(txt, removeHs=False, sanitize=True)


# ═══════════════════════════════════════════════════════════════════════════
# 6. MOL2 streaming
# ═══════════════════════════════════════════════════════════════════════════
def mol2_blocks(path):
    """
    Yield one pose at a time. Handles both DOCK MOL2 files (where each pose
    starts with a '##########' header before @<TRIPOS>MOLECULE) and standard
    multi-molecule MOL2 files (consecutive @<TRIPOS>MOLECULE records).
    """
    block, seen_mol = [], False
    with open(path) as fh:
        for line in fh:
            is_mol = line.startswith("@<TRIPOS>MOLECULE")
            if (line.startswith("##########") or is_mol) and seen_mol:
                yield "".join(block)
                block, seen_mol = [line], is_mol
            else:
                block.append(line)
                if is_mol:
                    seen_mol = True
    if block and seen_mol:
        yield "".join(block)


def sdf_blocks(path):
    """
    Stream an SDF as (name, energy, molblock) triples.

    Reading poses from the SDF reproduces the original pipeline bit-for-bit:
    napoli saw obabel's mol2->sdf conversion, and RDKit's own MOL2 reader
    perceives bonds slightly differently (~0.3% of ligands here).
    """
    buf, name = [], None
    with open(path) as fh:
        for line in fh:
            if not buf:
                name = line.strip().split()[0] if line.strip() else ""
            buf.append(line)
            if line.startswith("$$$$"):
                yield (name, "", "".join(buf[:-1]))
                buf, name = [], None
    if buf:
        yield (name or "unknown", "", "".join(buf))


def block_header(block_text):
    """
    Parse DOCK's '##########' preamble into {key: value}.

    The separator spacing is not stable across DOCK versions and scripts --
    both "Name: X" and "Name : X" occur in the wild -- so the key is split on
    the first colon and stripped. Matching on the raw substring "Name:" both
    misses the spaced form and collides with "Long Name:".
    """
    fields = {}
    for line in block_text.splitlines():
        if line.startswith("@<TRIPOS>MOLECULE"):
            break
        if not line.startswith("##########"):
            continue
        key, sep, val = line[10:].partition(":")
        if sep:
            fields[key.strip()] = val.strip()
    return fields


def _mol2_title(block_text):
    """The MOL2 record's own name: the line after @<TRIPOS>MOLECULE."""
    lines = block_text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("@<TRIPOS>MOLECULE") and i + 1 < len(lines):
            return lines[i + 1].strip()
    return ""


def block_name(block_text):
    return (block_header(block_text).get("Name")
            or _mol2_title(block_text) or "unknown")


def block_energy(block_text):
    return block_header(block_text).get("Total Energy", "")


# ═══════════════════════════════════════════════════════════════════════════
# 7. Scoring one pose
# ═══════════════════════════════════════════════════════════════════════════
def score_pose(lig_groups, prot_groups, prot_tree, calc, conf):
    """
    Enumerate protein-ligand group pairs within boundary_cutoff and run every
    applicable calculator, exactly as napoli's calc_interactions does -- except
    that only protein x ligand pairs are considered, which is what
    InteractionFilter.new_pli_filter() enforced.

    Also applies napoli's remove_inconsistencies() rule: unfavorable
    nucleophile-nucleophile and anion-nucleophile interactions are suppressed
    when the same atom pair already forms a strong Hydrogen bond.

    Returns {interaction_type: [(res_id, ligand_atom_ids), ...]}.
    """
    found = defaultdict(list)
    if prot_tree is None or not lig_groups:
        return found
    cutoff = conf.get("boundary_cutoff", 6.2)
    table = calc.table()

    lig_centroids = np.array([g.centroid for g in lig_groups])
    hits = prot_tree.query_ball_point(lig_centroids, cutoff)

    hbond_pairs = set()
    unfav = []  # (name, prot_group, lig_group) deferred for inconsistency filter

    for li, plist in enumerate(hits):
        lg = lig_groups[li]
        for pi in plist:
            pg = prot_groups[pi]
            for lf in lg.features:
                for pf in pg.features:
                    funcs = table.get(frozenset((lf, pf)))
                    if not funcs:
                        continue
                    for fn in funcs:
                        for name in fn(lg, pg, lf, pf):
                            if name == "Hydrogen bond":
                                hbond_pairs.add((pg.indices[0], lg.indices[0]))
                                found[name].append((pg.res_id, lg.indices))
                            elif name in ("Unfavorable nucleophile-nucleophile",
                                          "Unfavorable anion-nucleophile"):
                                unfav.append((name, pg, lg))
                            else:
                                found[name].append((pg.res_id, lg.indices))

    if unfav:
        for name, pg, lg in unfav:
            conflict = False
            if hbond_pairs:
                if name == "Unfavorable nucleophile-nucleophile":
                    pa = pg.indices[calc._partial_atom(pg, "Nucleophile")]
                    la = lg.indices[calc._partial_atom(lg, "Nucleophile")]
                    conflict = (pa, la) in hbond_pairs
                else:
                    # Unfavorable anion-nucleophile
                    if "Nucleophile" in lg.features and any(f in ANIONS for f in pg.features):
                        la = lg.indices[calc._partial_atom(lg, "Nucleophile")]
                        conflict = any((pa, la) in hbond_pairs for pa in pg.indices)
                    elif "Nucleophile" in pg.features and any(f in ANIONS for f in lg.features):
                        pa = pg.indices[calc._partial_atom(pg, "Nucleophile")]
                        conflict = any((pa, la) in hbond_pairs for la in lg.indices)
            if not conflict:
                found[name].append((pg.res_id, lg.indices))
    return found


def ligand_don_acc(mol, factory):
    """
    Ligand donor/acceptor atoms, using the old pipeline's own rules: family
    'Donor' AND at least one explicit hydrogen; family 'Acceptor' (the fdef
    keeps WeakAcceptor in a separate family, so no extra filtering is needed).
    """
    don, acc = set(), set()
    for feat in factory.GetFeaturesForMol(mol):
        fam = feat.GetFamily()
        if fam == "Donor":
            for i in feat.GetAtomIds():
                if any(nb.GetAtomicNum() == 1
                       for nb in mol.GetAtomWithIdx(i).GetNeighbors()):
                    don.add(i)
        elif fam == "Acceptor":
            acc.update(feat.GetAtomIds())
    return don, acc


def ligand_don_acc_from_groups(lig_groups):
    """
    Extract ligand donor/acceptor atom indices directly from already-perceived
    AtomGroups, avoiding a redundant second RDKit SMARTS perception pass.
    """
    don, acc = set(), set()
    for g in lig_groups:
        if "Donor" in g.features:
            for idx, nzs in zip(g.indices, g.nb_znums):
                if 1 in nzs:
                    don.add(idx)
        if "Acceptor" in g.features:
            acc.update(g.indices)
    return don, acc


def _resid_match(target_rid, candidate_rid):
    """Match (chain, resnum); target chain None matches any chain."""
    if candidate_rid is None:
        return False
    t_ch, t_num = target_rid
    c_ch, c_num = candidate_rid
    return c_num == t_num and (t_ch is None or c_ch == t_ch)


def find_inter(found, itype, target_rid):
    """
    Port of the old find_inter(). The 'Ionic' branch additionally required the
    same residue/ligand pair to be within hydrogen-bonding distance; that
    quirk is preserved. `target_rid` is `(chain, resnum)` where `chain` may be
    None (wildcard).
    """
    hits = found.get(itype, [])
    if itype != "Ionic":
        return any(_resid_match(target_rid, r) for r, _ in hits)
    hbonds = found.get("Hydrogen bond", [])
    for r, lig_ids in hits:
        if not _resid_match(target_rid, r):
            continue
        for hr, hids in hbonds:
            if hr == r and set(hids) & set(lig_ids):
                return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# 8. Config
# ═══════════════════════════════════════════════════════════════════════════
# YAML interaction 'type' -> the interaction name the engine emits.
TYPE_ALIASES = {
    "hbond": "Hydrogen bond",
    "weak_hbond": "Weak hydrogen bond",
    "weak_hbond_pi": "Weak hydrogen bond pi",
    "ionic": "Ionic",
    "repulsive": "Repulsive",
    "hydrophobic": "Hydrophobic",
    "cation_pi": "Cation-pi",
    "amide_pi": "Amide-aromatic stacking",
    "halogen_bond": "Halogen bond",
    "halogen_pi": "Halogen-pi",
    "chalcogen_bond": "Chalcogen bond",
    "chalcogen_pi": "Chalcogen-pi",
    # ion-multipole sub-types, addressable individually
    "cation_nucleophile": "Cation-nucleophile",
    "anion_electrophile": "Anion-electrophile",
    "unfavorable_anion_nucleophile": "Unfavorable anion-nucleophile",
    "unfavorable_cation_electrophile": "Unfavorable cation-electrophile",
    "contact": "Van der Waals",
    "vdw": "Van der Waals",
    "vdw_clash": "Van der Waals clash",
    "atom_overlap": "Atom overlap",
    "proximal": "Proximal",
}
# pi-stacking and multipolar produce several sub-type names; a column of the
# generic type is set when ANY of its sub-types fires.
TYPE_GROUPS = {
    "pi_stacking": [f"{a} pi-stacking" for a in
                    ("Face-to-face", "Face-to-edge", "Face-to-slope",
                     "Edge-to-edge", "Edge-to-face", "Edge-to-slope",
                     "Displaced face-to-face", "Displaced face-to-edge",
                     "Displaced face-to-slope")] + ["Pi-stacking"],
    "multipolar": ["Multipolar", "Parallel multipolar", "Antiparallel multipolar",
                   "Orthogonal multipolar", "Tilted multipolar",
                   "Unfavorable nucleophile-nucleophile",
                   "Unfavorable electrophile-electrophile"],
    "ion_multipole": ["Cation-nucleophile", "Anion-electrophile",
                      "Unfavorable anion-nucleophile",
                      "Unfavorable cation-electrophile"],
}


# Maps a YAML (type, short key) onto the napoli conf key it controls.
# This must be explicit: several types share short names ("max_da_dist" exists
# for both hbond and weak_hbond, "max_disp_ang" for five different types), so
# resolving them by prefix silently cross-contaminates thresholds -- e.g.
# weak_hbond's 4.0 A overwriting the strong H-bond's 3.3 A cutoff.
_CONF_SUFFIX = {
    "hbond": "_hb_inter",
    "weak_hbond": "_whb_inter",
    "weak_hbond_pi": "_whb_inter",
    "pi_stacking": "_pi_pi_inter",
    "halogen_bond": "_xbond_inter",
    "chalcogen_bond": "_ybond_inter",
    "multipolar": "_multipolar_inter",
    "ion_multipole": "_ion_multipole_inter",
}
_CONF_EXPLICIT = {
    ("amide_pi", "max_cc_dist"): "max_cc_dist_amide_pi_inter",
    ("amide_pi", "max_dihed_ang"): "max_dihed_ang_amide_pi_inter",
    ("amide_pi", "max_disp_ang"): "max_disp_ang_pi_pi_inter",
    ("hydrophobic", "max_dist"): "max_dist_hydrop_inter",
    ("hydrophobic", "min_surf_size"): "min_surf_size",
    ("hydrophobic", "min_inter_atom_in_surf"): "min_inter_atom_in_surf",
    ("cation_pi", "max_dist"): "max_dist_cation_pi_inter",
    ("ionic", "max_dist_attract"): "max_dist_attract_inter",
    ("ionic", "max_dist_repuls"): "max_dist_repuls_inter",
    ("proximal", "min_dist"): "min_dist_proximal",
    ("proximal", "max_dist"): "max_dist_proximal",
    ("contact", "vdw_tolerance"): "vdw_tolerance",
    ("contact", "vdw_clash_tolerance"): "vdw_clash_tolerance",
}


def load_config(path):
    with open(path) as fh:
        doc = yaml.safe_load(fh) or {}
    conf = dict(DEFAULT_CONF)
    unknown = []
    for _type, over in (doc.get("thresholds") or {}).items():
        for k, v in (over or {}).items():
            key = _CONF_EXPLICIT.get((_type, k))
            if key is None:
                cand = k + _CONF_SUFFIX.get(_type, "")
                key = cand if cand in DEFAULT_CONF else (k if k in DEFAULT_CONF else None)
            if key is None:
                unknown.append(f"{_type}.{k}")
                continue
            conf[key] = v
    if unknown:
        print(f"  ⚠ ignored unrecognised thresholds: {unknown}")
    if "boundary_cutoff" in doc:
        conf["boundary_cutoff"] = doc["boundary_cutoff"]

    sat = doc.get("satisfaction_criteria", "hbond")
    if sat not in ("hbond", "weak_hbond"):
        raise ValueError(
            f"unknown satisfaction_criteria {sat!r}; expected 'hbond' or 'weak_hbond'")

    pocket_raw = doc.get("pocket_residues") or []
    if isinstance(pocket_raw, str):
        pocket_raw = pocket_raw.replace(",", " ").split()
    pocket_resids = {_parse_res_spec(r) for r in pocket_raw}

    entries = []
    for item in doc.get("interactions") or []:
        itype = item.get("type")
        if itype not in TYPE_ALIASES and itype not in TYPE_GROUPS:
            raise ValueError(
                f"unknown interaction type {itype!r}. Valid types:\n  "
                + "\n  ".join(sorted(set(TYPE_ALIASES) | set(TYPE_GROUPS))))

        # 'residue: "A:13"' or 'residues: ["A:13", "A:14", ...]'.
        if "residues" in item:
            res_list = item["residues"]
            if isinstance(res_list, str):          # "11, 12, 13" or "11 12 13"
                res_list = res_list.replace(",", " ").split()
            if "residue" in item:
                raise ValueError(f"interaction {itype!r} sets both "
                                 f"'residue' and 'residues'; use one")
        else:
            res_list = [item["residue"]]
        if not res_list:
            raise ValueError(f"interaction {itype!r} lists no residues")
        res_list = [str(r) for r in res_list]

        label = item.get("label")
        # How a residue list becomes columns:
        #   merge: true/false      explicit
        #   fixed label, >1 residue  -> ONE merged column (a pocket): naming a
        #                               set of residues with a single name can
        #                               only mean "any of these"
        #   otherwise              -> one column per residue
        merge = item.get("merge")
        if merge is None:
            merge = bool(label) and "{" not in label and len(res_list) > 1
        if merge and not label and len(res_list) > 1:
            raise ValueError(
                f"interaction {itype!r} sets merge=true over {len(res_list)} "
                f"residues without a 'label'; provide an explicit column name.")
        if merge and label and "{" in label:
            raise ValueError(
                f"interaction {itype!r} is merged into one column but its "
                f"label {label!r} contains a placeholder, which would need a "
                f"single residue to fill in. Use a fixed label.")

        groups = [res_list] if merge else [[r] for r in res_list]
        for grp in groups:
            resids, nums, chains = [], [], []
            for res in grp:
                chain, num = _parse_res_spec(res)
                resids.append((chain, num))
                nums.append(num)
                chains.append(chain)
            entries.append({
                "type": itype,
                "resids": resids,
                "resnums": nums,
                "chains": chains,
                "residues": grp,
                "merged": merge,
                # Resolved once the receptor is perceived: only then is the
                # residue NAME known. See resolve_labels().
                "label": label or f"{itype}_{grp[0]}",
            })
    return conf, entries, sat, (doc.get("resname_aliases") or {}), pocket_resids


def _lookup_canon(canon_by_resid, rid):
    """Look up canonical resname for (chain, num); wildcard chain picks first match."""
    ch, num = rid
    if ch is not None:
        return canon_by_resid.get(rid)
    for (c, n), name in canon_by_resid.items():
        if n == num:
            return name
    return None


def resolve_labels(entries, canon_by_resid, aliases=None):
    """
    Expand {...} placeholders in column labels now that the receptor has been
    perceived. Available fields: res_key ("ASP-13"), resname, resnum, chain,
    residue (the config string). Residues missing from the PDB get "UNK".

    `aliases` renames residues for display only, e.g. {HID: HIS, HIE: HIS} to
    undo AMBER protonation naming in the column headers. It never affects
    which residue is matched.
    """
    aliases = aliases or {}
    seen = {}
    for e in entries:
        if "{" in e["label"]:
            rid0 = e["resids"][0]
            ch0, num0 = rid0
            raw_name = _lookup_canon(canon_by_resid, rid0) or "UNK"
            disp_name = aliases.get(raw_name, raw_name)
            res_key = f"{disp_name}-{num0}"
            e["label"] = e["label"].format(
                res_key=res_key,
                resname=disp_name,
                resnum=num0,
                chain=ch0 or "",
                residue=e["residues"][0],
                type=e["type"],
            )
        seen.setdefault(e["label"], 0)
        seen[e["label"]] += 1
    dupes = sorted(k for k, v in seen.items() if v > 1)
    if dupes:
        raise ValueError(f"duplicate column names in config: {dupes}")
    return entries


# ═══════════════════════════════════════════════════════════════════════════
# 9. Worker plumbing
# ═══════════════════════════════════════════════════════════════════════════
_G = {}


def _init(fdef, pdb, conf_map, entries, strict, legacy_unsat, context,
          sat_criteria="hbond", extra_resids=None):
    conf = Conf(conf_map)
    factory = build_factory(fdef)
    keep_resids = {rid for e in entries for rid in e["resids"]}
    if extra_resids:
        keep_resids |= set(extra_resids)
    mol, groups, kept, canon_by_resid = load_receptor(
        pdb, keep_resids, factory, context)
    from scipy.spatial import cKDTree
    prot_tree = (cKDTree(np.array([g.centroid for g in groups]))
                 if groups else None)
    need_proximal = any(e["type"] == "proximal" for e in entries)
    sat_types = (("Hydrogen bond",) if sat_criteria == "hbond"
                 else ("Hydrogen bond", "Weak hydrogen bond",
                       "Weak hydrogen bond pi"))
    _G.update(
        factory=factory, conf=conf,
        prot_groups=groups,
        prot_tree=prot_tree,
        calc=Calculator(conf, strict_donor_rules=strict,
                        add_proximal=need_proximal),
        entries=entries, legacy_unsat=legacy_unsat,
        sat_types=sat_types,
    )
    return kept, canon_by_resid


def _score(item):
    """
    Score one pose. `item` is either a raw MOL2 block (str) or a
    (name, energy, molblock) triple coming from an SDF.
    """
    if isinstance(item, tuple):
        name, energy, molblock = item
        mol = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=True)
    else:
        hdr = block_header(item)
        name = hdr.get("Name") or _mol2_title(item) or "unknown"
        energy = hdr.get("Total Energy", "")
        mol = ligand_from_mol2(item)
    if mol is None:
        # Report which pose was dropped rather than only how many.
        return None, name, energy

    factory, conf = _G["factory"], _G["conf"]
    lig_groups = _groups_from_mol(mol, factory, True, _lig_res_meta)
    found = score_pose(lig_groups, _G["prot_groups"], _G["prot_tree"],
                       _G["calc"], conf)

    don, acc = ligand_don_acc_from_groups(lig_groups)
    hb_atoms = set()
    has_sat_hb = False
    for st in _G["sat_types"]:
        hits = found.get(st)
        if hits:
            has_sat_hb = True
            for _r, ids in hits:
                hb_atoms.update(ids)

    if _G["legacy_unsat"] and not has_sat_hb:
        # The original broke out of the loop when a pose had no H-bond at all
        # and so reported 0 unsatisfied instead of all-unsatisfied.
        n_ud = n_ua = 0
    else:
        n_ud = len(don - hb_atoms)
        n_ua = len(acc - hb_atoms)

    bits = []
    for e in _G["entries"]:
        # An entry covers one residue, or several when merged into a single
        # "pocket" column, in which case any of them firing sets the bit.
        names = TYPE_GROUPS.get(e["type"]) or \
            [TYPE_ALIASES.get(e["type"], e["type"])]
        hit = 0
        for rid in e["resids"]:
            if any(find_inter(found, n, rid) for n in names):
                hit = 1
                break
        bits.append(hit)
    return [name, len(don), len(acc), n_ud, n_ua] + bits, name, energy


def batched(it, size):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# ═══════════════════════════════════════════════════════════════════════════
# 10. Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mol2", metavar="POSES",
                   help="docked poses: MOL2 (fast path) or SDF (reproduces "
                        "the original's obabel-derived perception exactly)")
    p.add_argument("pdb")
    p.add_argument("config")
    p.add_argument("-o", "--output", default="interactions.csv")
    p.add_argument("-j", "--procs", type=int, default=1,
                   help="worker processes (0 = all cores)")
    p.add_argument("--batch", type=int, default=2000)
    p.add_argument("--fdef", default=DEFAULT_FDEF,
                   help="pharmacophore definitions file (default: LUNA.fdef)")
    p.add_argument("--energy-out")
    p.add_argument("--modern-header", action="store_true",
                   help="use descriptive column names instead of the old ones")
    p.add_argument("--no-strict-donor", action="store_true",
                   help="disable strict_donor_rules (the original driver set it True)")
    p.add_argument("--legacy-unsatisfied", action="store_true",
                   help="reproduce the original's unsatisfied-count bug")
    p.add_argument("--site-context", type=int, default=1,
                   help="extend receptor selection by +/-N residues (default 1)")
    p.add_argument("--pocket-sample", type=int, default=200,
                   help="scan first N poses to auto-perceive surrounding binding-site "
                        "residues for accurate unsatisfied counts (default 200; 0 to disable)")
    args = p.parse_args()
    if args.procs == 0:
        args.procs = os.cpu_count() or 1

    conf_map, entries, sat_criteria, aliases, pocket_resids = load_config(args.config)
    print(f"Config: {len(entries)} interaction columns from {args.config} "
          f"(satisfaction={sat_criteria})")

    t0 = time.time()
    auto_pocket = set()
    if args.pocket_sample > 0:
        scan_cut = conf_map.get("boundary_cutoff", 6.2) + 0.8
        auto_pocket = scan_pocket_residues(
            args.mol2, args.pdb, scan_cut, max_poses=args.pocket_sample)
    extra_resids = pocket_resids | auto_pocket

    kept, canon_by_resid = _init(
        args.fdef, args.pdb, conf_map, entries,
        not args.no_strict_donor, args.legacy_unsatisfied,
        args.site_context, sat_criteria=sat_criteria, extra_resids=extra_resids)
    print(f"Receptor: perceived {len(kept)} residues in {time.time()-t0:.1f}s "
          f"({len(_G['prot_groups'])} atom groups)")
    resolve_labels(entries, canon_by_resid, aliases)
    missing = sorted({r for e in entries
                      for r, rid in zip(e["residues"], e["resids"])
                      if _lookup_canon(canon_by_resid, rid) is None})
    if missing:
        print(f"  ⚠ {len(missing)} configured residues absent from the PDB "
              f"(their columns can only be 0): {', '.join(missing[:10])}"
              + (" ..." if len(missing) > 10 else ""))

    if args.modern_header:
        header = ["id", "n_donors", "n_acceptors", "n_unsat_donors",
                  "n_unsat_acceptors"]
    else:
        header = ["id", "#_donors", "#_acceptors", "#_unstatisfied_donors",
                  "#_unstatisfied_acceptors"]
    header += [e["label"] for e in entries]

    # The receptor is already perceived in this process; on Linux fork() the
    # workers inherit it copy-on-write. Passing an initializer instead would
    # re-run the (seconds-long) perception once per worker for no gain.
    pool = None
    if args.procs > 1:
        ctx = mp.get_context("fork")
        pool = ctx.Pool(args.procs)
    efh = open(args.energy_out, "w") if args.energy_out else None
    n = skipped = 0
    skipped_names = []
    t0 = time.time()

    try:
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            reader = (sdf_blocks(args.mol2)
                      if args.mol2.lower().endswith((".sdf", ".sd"))
                      else mol2_blocks(args.mol2))
            for batch in batched(reader, args.batch):
                res = (pool.imap(_score, batch, chunksize=32) if pool
                       else map(_score, batch))
                for r in res:
                    n += 1
                    row, name, energy = r
                    if row is None:
                        skipped += 1
                        skipped_names.append(name)
                        continue
                    w.writerow(row)
                    if efh:
                        efh.write(f"{name} {energy}\n")
                el = time.time() - t0
                print(f"  {n:>9,} poses | {el:6.1f}s | {n/max(el,1e-3):,.0f}/s",
                      flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
        if efh:
            efh.close()

    el = time.time() - t0
    print(f"\nposes={n:,} skipped={skipped} wall={el:.1f}s "
          f"({n/max(el,1e-3):,.0f}/s) -> {args.output}")
    if skipped_names:
        print(f"  ⚠ {skipped} pose(s) RDKit could not sanitise (bad valences "
              f"in the input): {', '.join(skipped_names[:10])}"
              + (" ..." if len(skipped_names) > 10 else ""))


if __name__ == "__main__":
    main()

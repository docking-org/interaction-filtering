# ifp-napoli

Protein–ligand interaction fingerprints for DOCK poses. A modern
re-implementation of the napoli/LUNA engine used by the old
`ifp_interactions.py` pipeline: same chemistry, same thresholds, same output
format — roughly a thousand times faster, and without several bugs that were
silently corrupting the old results.

**~960–1,080 poses/s on 64 cores, ~120 MB of RAM.** A 300K-pose MOL2 takes about
five minutes on one node, start to finish, with no chunking and no job array.

---

## Quick start

```bash
./selftest.sh                       # verify the install (~1 min)

./run_ifp.sh poses.mol2 receptor.pdb config.yaml out
#   -> out.interactions.csv
#   -> out.zincid.energy
```

Start from `example_config.yaml`; it documents every option and every
interaction type. A real, working multi-interaction config is in
`examples/d4/d4_ifp.yaml` (Dopamine D4 receptor; Lyu et al., *Nature* 2019).

## Requirements

Python 3 with `rdkit`, `numpy`, `scipy`, `pyyaml`. On the BKS cluster:

```bash
conda activate <your env with rdkit>
# or point the scripts at an interpreter directly:
export IFP_PYTHON=/path/to/env/bin/python
```

`selftest.sh` checks all four and prints their versions.

## Input

**Poses** — `.mol2` (what DOCK writes) or `.sdf`, selected by extension.
Prefer MOL2: the old pipeline converted to SDF with OpenBabel first, and that
conversion fails to kekulise protonated fused N-heterocycles, leaving the ring
non-aromatic and invisible to every π interaction. Measured over 4,998 ligands:
the SDF loses rings for 2.0% of them and never gains any. Reading MOL2 directly
is also one less pass over the data and no ~1 GB of intermediate files.

**Receptor** — a PDB. Hydrogens are optional, but note what their absence
means: with `strict_donor_rules` on (the default, matching the old pipeline) a
donor must carry an explicit H, so a receptor without hydrogens can accept
H-bonds but never donate them. That was true of every old run with an H-less
receptor PDB.

AMBER protonation names (ASH, GLH, HID, HIE, HIP, CYX) are handled correctly —
see "What was wrong before" below.

**Config** — YAML. Interactions of interest are data, not Python:

```yaml
interactions:
  - type: hbond                            # one column per residue,
    label: "Hydrogen bond/{res_key}"       # named "Hydrogen bond/ASP-13"
    residues: [A:11, A:12, A:13, A:14, A:43, A:57]

  - type: pi_stacking                      # auto-named: pi_stacking_A:43, ...
    residues: [A:43, A:130]

  - type: vdw                              # ONE merged column, 1 if ANY of
    label: vdw_pocket                      # these residues makes the contact
    residues: [A:119, A:122, A:126, A:129]

  - type: hydrophobic
    residue: "A:223"
```

A residue list gives one column per residue. Give the list a single plain
`label` and it becomes one merged "pocket" column instead — or say
`merge: true` / `merge: false` explicitly. Labels may use `{res_key}`,
`{resname}`, `{resnum}`, `{chain}`, `{residue}` and `{type}`; with
`label: "Hydrogen bond/{res_key}"` the headers come out byte-identical to the
old pipeline's.

Supported types: `hbond`, `weak_hbond`, `weak_hbond_pi`, `ionic`, `repulsive`,
`hydrophobic`, `pi_stacking`, `amide_pi`, `cation_pi`, `halogen_bond`,
`halogen_pi`, `chalcogen_bond`, `chalcogen_pi`, `multipolar`, `ion_multipole`,
`vdw`, `vdw_clash`, `atom_overlap`, `contact`, `proximal`, plus the
individually addressable ion-multipole sub-types `cation_nucleophile`,
`anion_electrophile`, `unfavorable_anion_nucleophile` and
`unfavorable_cation_electrophile`. An unknown type is rejected at load time.

Thresholds default to napoli's `DefaultInteractionConf` (including the lab's
tightened 3.3 / 2.5 Å H-bond); override only what you change.

## Output

`<prefix>.interactions.csv` — identical in shape to the old pipeline:

```
id, #_donors, #_acceptors, #_unstatisfied_donors, #_unstatisfied_acceptors, <one 0/1 column per configured interaction>
```

With `label: "Hydrogen bond/{res_key}"` the column names come out byte-identical
to the old ones, so existing downstream scripts keep working.
`<prefix>.zincid.energy` is the `<name> <energy>` list.

The fingerprint file (`poses_*.csv`) is **not** produced; `combine_ifp.py` needs
a small edit if you relied on it.

Poses RDKit cannot sanitise (bad valences in the MOL2 bond block) are skipped
and **named** in the summary, so silent data loss is visible.

## Options

```
-j N                 worker processes (0 = all cores)
--batch N            poses per batch (default 2000; lower it to cut memory)
--modern-header      descriptive column names instead of the old ones
--site-context N     extend receptor perception by ±N residues (default 1)
--pocket-sample N    scan first N poses to auto-perceive surrounding pocket
                     residues for accurate unsatisfied counts (default 200; 0 to disable)
--no-strict-donor    allow donors without an explicit hydrogen
--legacy-unsatisfied reproduce the old unsatisfied-count bug (see below)
--fdef FILE          alternative pharmacophore definitions
```

## What was wrong before

The port was validated against the old engine pose by pose. Where the two
disagree, it is because of one of these — all verified, not inferred:

1. **Whole residues were being discarded.** `MyBio`'s `is_residue()` calls
   Biopython's `is_aa(resname)`, which is False for **HID, HIE, ASH, CYX**.
   Those residues fell through to `is_nucleotide()` and were then dropped by
   the protein–ligand filter's `ignore_nucl_lig=True`. In AMBER-prepared
   receptors that silently removed protonated Asp/His and disulfide Cys
   residues from every interaction type, leaving configured columns permanently
   zero.

2. **Plane normals were fitted with a model that cannot represent a vertical
   plane.** `calc_normal` minimised `z = a·x + b·y + c`; for a ring standing
   vertical in the PDB frame the fit does not converge and silently returns
   `(0,0,1)` — a horizontal ring. 0.13% of ligand aromatic rings, each ~76°
   wrong. The same function is used for dipole planes, where a reference atom
   with one heavy neighbour made it fit a "plane" through two points. This port
   uses an SVD.

3. **OpenBabel de-aromatised fused N-heterocycles** during the mol2→sdf step
   (see "Input").

4. **Unsatisfied donor/acceptor counts were wrong.** The old loop `break`ed
   when a pose had no H-bond at all, reporting 0 unsatisfied instead of all.
   `"0,0"` in old output usually means "no H-bonds", not "all satisfied".
   `--legacy-unsatisfied` reproduces it if you need to match old numbers.

5. **Weak H-bonds never appeared.** The old driver dropped
   `Weak hydrogen bond` before writing output, so `weak_hbond` and
   `weak_hbond_pi` could not fire.

6. **Residue matching was a substring test** (`'ASP-13' in group_string`), so
   `ASP-13` would also match `ASP-130`. This port matches exact keys.

Things to know that are *not* bugs: `min_surf_size` and
`min_inter_atom_in_surf` are applied per atom, not per hydrophobic surface, in
napoli and here — any value above 1 switches hydrophobic contacts off.

### Two deliberate differences from the old engine

* **The unsatisfied counts are not the old ones, and that is the point.** The
  old `#_unstatisfied_donors` / `#_unstatisfied_acceptors` columns are mostly
  meaningless: whenever a pose had no H-bond at all, the old loop `break`ed and
  wrote `0,0` — "all satisfied" — when it meant "nothing was found". Across
  archived docking campaigns checked, this affects 18% to 95% of rows. Use
  `--legacy-unsatisfied` only to reproduce old numbers, never to interpret
  them.

* **Intramolecular H-bonds do not count as satisfying here.** The old driver
  let a ligand-internal H-bond (`LIG-9999/N1 <-> LIG-9999/O3`) mark a donor
  satisfied, although `new_pli_filter()` was supposed to restrict it to
  protein–ligand pairs. This port enumerates protein x ligand only. It explains
  the residual 2–4.5% of rows where the two still differ after the `break` bug
  is accounted for.

### A limit to know about: RDKit stops at 1000 SMARTS matches

RDKit's feature matching silently truncates at 1000 hits per pattern.
`LUNA.fdef` defines `AtomGroup [!#1]` — a catch-all over every heavy atom —
so a receptor selection above ~1000 heavy atoms used to lose the `Atom` family
on every atom past the limit, and with it **all Van der Waals, atom-overlap and
proximal contacts** for those residues, with no warning. The `Atom` family is
now assigned directly instead of through SMARTS, and any *other* family that
comes back at exactly 1000 prints a warning.

Keep the configured residue list at binding-site scale anyway (which is what
napoli itself perceived, per pose). Selecting a whole 292-residue receptor
still truncates `WeakDonor`, which feeds `weak_hbond` and `weak_hbond_pi`; a
73–180 residue pocket stays under every limit and is much faster to perceive.

## Validation

* 100,001 poses, 6.6M flag cells vs the old pipeline: identical header,
  **0 misses** and 0 donor/acceptor count mismatches on the SDF path.
* All ~25 interaction types, 50 poses, raw interaction maps dumped from both
  engines: **593 calls agreed, 1 old-only, 182 new-only** — of which 162 are on
  the three residues the old engine could not see and 19 are the two-point
  plane fit above.
* Perception is driven by LUNA's MIT-licensed `LUNA.fdef` SMARTS definitions
  (shipped here from `keiserlab/LUNA`), not re-derived, so it is faithful by
  construction.

Re-run against archived lab docking campaigns (6 receptors, 16 datasets,
>9.4M flag cells validated), scoring each with the residue list taken from
that project's own `scripts/ifp_interactions.py`: interaction flags agreed at
**99.97–100.00%** (excluding residues silently dropped by the old engine's
AMBER-naming bug).

Every residual differing cell is a contact sitting on the distance cutoff:
median |distance − cut| of **0.0006 Å** (due to 3-decimal distance rounding in
the old engine vs unrounded float64 here). Donor and acceptor counts agree on
>99.2–99.9% of poses; the remainder is OpenBabel normalising bond orders and
tautomers in the old SDF path (feeding this engine the same SDF reproduces the
old counts exactly).

The old runs also silently dropped up to ~1% of poses (obabel/RDKit
sanitisation failures, never reported); all of them score here.

## Files

```
ifp_napoli.py          the engine (single file, no package to install)
LUNA.fdef              pharmacophore definitions, from keiserlab/LUNA (MIT)
LICENSE                MIT license and third-party notices
run_ifp.sh             convenience wrapper
selftest.sh            dependency check + known-good regression test
example_config.yaml    documented template
examples/d4/           Dopamine D4 (Lyu et al., Nature 2019): receptor, 50 poses, config, expected CSV
```

## License & Citations

Released under the **MIT License** (see `LICENSE`). If you use this tool in published work, please cite LUNA / nAPOLI:

* Fassio, A. V. et al. *Prioritizing Virtual Screening with Interpretable Interaction Fingerprints.* J. Chem. Inf. Model. (2022), https://doi.org/10.1021/acs.jcim.2c00695 (LUNA).
* Fassio, A. V. et al. *nAPOLI: A Graph-Based Strategy to Detect and Visualize Conserved Protein–Ligand Interactions in Large-Scale.* IEEE/ACM Trans. Comput. Biol. Bioinform. 17, 1317–1328 (2020).
* Example D4 docking dataset: Lyu, J. et al. *Ultra-large library docking for discovering new chemotypes.* Nature 566, 224–229 (2019).

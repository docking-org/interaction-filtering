# Protein-ligand interaction filtering

Protein–ligand interaction filtering for ligand poses. A modern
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

## Acknowledgments & Provenance

This tool is a clean Python 3 re-implementation of the large-scale DOCK interaction-filtering pipeline originally built by **Jiankun Lyu** (Shoichet Lab, UCSF) on top of the **nAPOLI / LUNA** protein–ligand interaction engine developed by **Alexandre V. Fassio**, **Michael J. Keiser** (UCSF), **Rafaela S.Ferreira**, and **Raquel C. de Melo-Minardi** (UFMG). The pharmacophore SMARTS rules (`LUNA.fdef`) and geometric interaction definitions follow `keiserlab/LUNA` (MIT License), retaining Jiankun Lyu's tightened hydrogen-bond distance cutoffs (3.3 Å D···A, 2.5 Å H···A) used in Shoichet Lab large-library docking screens.

## License & Citations

Released under the **MIT License** (see `LICENSE`). If you use this tool in published work, please cite LUNA / nAPOLI:

* Fassio, A. V. et al. *Prioritizing Virtual Screening with Interpretable Interaction Fingerprints.* J. Chem. Inf. Model. (2022), https://doi.org/10.1021/acs.jcim.2c00695 (LUNA).
* Fassio, A. V. et al. *nAPOLI: A Graph-Based Strategy to Detect and Visualize Conserved Protein–Ligand Interactions in Large-Scale.* IEEE/ACM Trans. Comput. Biol. Bioinform. 17, 1317–1328 (2020).
* Example D4 docking dataset: Lyu, J. et al. *Ultra-large library docking for discovering new chemotypes.* Nature 566, 224–229 (2019).

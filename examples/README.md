# LQ-Molecule · Structure to prediction

Run from this directory in the LQ-Molecule 1.0.0 inference environment. Set `MODEL_DIR` to a local release containing `weights/` and `assets/ccd/`. Use Biotite 1.x for mmCIF, OpenMM for multichain protein and RNA, and Biopython and RDKit for complexes.

| CASE | Input | DT (ns) |
| --- | --- | --- |
| protein | One protein chain | 1 |
| multichain | Two or more protein chains | 1 |
| rna | RNA only | 0.5 |
| complex | Protein and one noncovalent ligand in the same file | 1 |

Choose a row above and set `EXT` to `pdb` or `cif`. The two formats describe the same synthetic examples. Preparation runs on CPU. The prediction command requires CUDA.

```bash
MODEL_DIR=/path/to/model
CASE=rna
DT=0.5
EXT=cif
python "prepare_${CASE}.py" "$CASE.$EXT" --model-dir "$MODEL_DIR" --out "$CASE-$EXT.pt"
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt "$CASE-$EXT.pt" --out-dir "run-$CASE-$EXT" --future-frames 1 --dt-ns "$DT"
```

For your own structure, replace the input path with a PDB, .cif or .mmcif file and use fresh output paths. Supply one model with complete standard chains, distinct chain IDs and consecutive numbering. Resolve alternate locations and insertions first. Cross-links are unsupported. A ligand must contain 3–80 heavy atoms with CCD atom names and no hydrogens.

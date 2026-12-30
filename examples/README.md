# LQ-Molecule · Structure to prediction

Follow the [quickstart](../README.md#quickstart) to install dependencies and set `MODEL_DIR`. Run the commands below from the repository root.

| CASE | Input | DT (ns) |
| --- | --- | --- |
| protein | One protein chain | 1 |
| multichain | Two or more protein chains | 1 |
| rna | RNA only | 0.5 |
| complex | Protein and one noncovalent ligand in the same file | 1 |

Choose a row above and set `EXT` to `pdb` or `cif`. The two formats describe the same synthetic examples. Preparation runs on CPU. The prediction command requires CUDA.

```bash
CASE=rna
DT=0.5
EXT=cif
python "examples/prepare_${CASE}.py" "examples/$CASE.$EXT" --model-dir "$MODEL_DIR" --out "$CASE-$EXT.pt"
lq-molecule-predict --neural-only --model-dir "$MODEL_DIR" --input-pt "$CASE-$EXT.pt" --out-dir "run-$CASE-$EXT" --future-frames 1 --dt-ns "$DT"
```

For your own structure, replace the input path with a PDB, .cif or .mmcif file and use fresh output paths. Supply one model with at most 4,096 heavy atoms. Each chain needs a distinct ID and at least two complete, consecutively numbered standard residues. Resolve alternate locations and insertions first. Cross-links and PDB files containing `CONECT`, `LINK` or `SSBOND` records are unsupported. A ligand must contain 3–80 heavy atoms with CCD atom names and no hydrogens.

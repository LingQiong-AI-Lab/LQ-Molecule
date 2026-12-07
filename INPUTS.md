# Prepared input contract

LQ-molecule accepts prepared model features. It does not include a raw PDB/mmCIF/SMILES preprocessing or force-field parameterization pipeline. The paths in the quickstart commands refer to files you prepare for the same molecular system; this release supplies no example test cases or benchmark data.

## Neural inference

`--input-pt` must point to a `torch.save` file containing a feature dictionary, or a dictionary with a `features` member. The loader uses `torch.load(..., weights_only=True)`, so provide plain tensors, numbers, strings and nested dictionaries rather than custom Python objects. Required model features include current all-atom coordinates and masks (`core_current_xyz`, `core_atom_mask`), atom-to-token mapping (`atom_to_token_idx`), residue and element features, covalent bonds and the pretrained backbone input features. If static Pairformer features (`s_inputs`, `s`, `z`) are absent, the loader computes them from the backbone input features on a GPU. A file containing only Cartesian coordinates is insufficient.

For a prepared feature file, start with:

```bash
lq-molecule-predict --neural-only --input-pt /path/to/input.pt --out-dir outputs/neural --future-frames 40 --dt-ns 1.0 --gpu 0
```

## Force-field guided inference

The following inputs must describe the same atom ordering and chemical system:

- `--input-pt`: the prepared model features above.
- `--bundle`: a directory containing `metadata.json`, `topology.npz` and `complex.xml`. The metadata must document verified atom mapping and charges; the selected OpenMM force-field runtime also checks its force-field identity. `topology.npz` contains atomic numbers, reference coordinates, bonds and heavy-atom indices. The serialized OpenMM system must be nonperiodic and match those coordinates.
- `--parameters`: a NumPy `.npz` file with soft-guidance geometry parameters (bond, angle, chirality, peptide and interaction-radius arrays) for that atom ordering.
- `--repair-mapping`: a NumPy `.npz` file containing a `perm` integer permutation from observed heavy atoms to the chemistry bundle's heavy-atom order. The CLI rejects a non-permutation or atom-count mismatch.
- `--anchor-npz`: optional initial-anchor metadata.

The package checks file presence and selected consistency conditions, but it does not construct these files. Do not mix bundles or parameter sets from different systems. If you have only a raw structure, prepare these inputs with a compatible external preprocessing and force-field workflow before using the guided command.

The `--physics-python` interpreter used for guided inference must have OpenMM, NumPy, SciPy, PyTorch and Numba installed. The Conda environment includes them; if you use a separate OpenMM environment, install these dependencies there as well.

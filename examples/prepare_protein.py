# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the repository LICENSE.
"""LQ-Molecule 1.0.0 | Single-chain PDB or mmCIF to neural inference input.

In the LQ-Molecule environment, run
    python prepare_protein.py protein.pdb --model-dir /path/to/model --out input.pt

Use a local release with weights/ and assets/ccd/. Choose a new output file.
Supply one complete standard protein chain with consecutive residue numbers,
no alternate locations, insertions, disulfides or ligands. Water and hydrogen
are ignored. The synthetic Gly-Gly example has 2 residues and 9 heavy atoms.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import one_hot

from lq_molecule import resolve_pretrained_dir, resolve_weights_and_ccd
from lq_molecule.integrity import CIF_SHA256, RDKIT_SHA256, verify_file


def records(path):
    if path.suffix.lower() == ".pdb":
        yield from pdb_records(path)
        return
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        raise ValueError("Expected PDB or mmCIF")
    from biotite.structure.io.pdbx import CIFFile

    doc = CIFFile.read(path)
    if len(doc) != 1:
        raise ValueError("Provide one mmCIF block")
    block = doc.block
    if "struct_conn" in block:
        types = block["struct_conn"]["conn_type_id"].as_array(str)
        if any(t.lower().startswith(("disulf", "covale", "metalc")) for t in types):
            raise ValueError("Cross-links and metal coordination are unsupported")
    site = block["atom_site"]

    def col(key, default=None):
        if key in site:
            return site[key].as_array(str)
        if default is not None:
            return [default] * site.row_count
        raise ValueError(f"Missing atom_site.{key}")

    if len(set(col("pdbx_PDB_model_num", "1"))) != 1:
        raise ValueError("Provide one model only")
    labels = col("label_seq_id", ".")
    authors = col("auth_seq_id", ".")
    for i, row in enumerate(zip(col("group_PDB"), col("label_asym_id"),
                                col("pdbx_PDB_ins_code", "."), col("label_comp_id"),
                                col("label_atom_id"), col("label_alt_id", "."),
                                col("type_symbol"), col("occupancy"),
                                zip(col("Cartn_x"), col("Cartn_y"), col("Cartn_z")))):
        kind, chain, ins, res, name, alt, elem, occ, xyz = row
        if res == "HOH":
            continue
        if chain in {"", ".", "?"} or alt not in {"", "."} or ins not in {"", ".", "?"}:
            raise ValueError("Check chain IDs, alternate locations and insertions")
        seq = labels[i] if labels[i] not in {"", ".", "?"} else authors[i]
        yield (kind, chain, seq, "", res, name, "", elem, occ, xyz)


def pdb_records(path):
    model = False
    seen = False
    ended = False
    with path.open(encoding="ascii") as stream:
        for line in stream:
            kind = line[:6].strip()
            if kind in {"SSBOND", "LINK", "CONECT"}:
                raise ValueError(f"Unsupported connectivity: {kind}")
            if kind == "MODEL":
                if model or seen:
                    raise ValueError("Provide one model only")
                model = True
            if kind in {"TER", "ENDMDL", "END"} and seen:
                ended = True
            if kind not in {"ATOM", "HETATM"}:
                continue
            if line[17:20].strip() == "HOH":
                continue
            if ended:
                raise ValueError("Unexpected atoms after a chain or model boundary")
            seen = True
            yield (kind, line[21:22].strip(), line[22:26], line[26:27].strip(),
                   line[17:20].strip(), line[12:16].strip(), line[16:17].strip(),
                   line[76:78].strip(), line[54:60],
                   [line[j:j + 8] for j in (30, 38, 46)])


def read_structure(path):
    rows = records(path)
    names, residues, coords, starts = [], [], [], []
    chain = previous = None
    for kind, ch, idx, ins, res, name, alt, elem, occ, xyz in rows:
        if res == "HOH":
            continue
        if kind != "ATOM":
            raise ValueError("Only protein ATOM records and optional HOH are supported")
        if ins or alt:
            raise ValueError("Resolve insertions and alternate locations before packing")
        if chain is None:
            chain = ch
        if ch != chain:
            raise ValueError("Provide a single chain")
        if elem.upper() in {"H", "D"}:
            continue
        if not name or elem.upper() not in {"C", "N", "O", "S"} or elem.upper() != name[0]:
            raise ValueError("Missing or inconsistent heavy-atom element")
        if not 0 < float(occ) <= 1:
            raise ValueError("Expected positive occupancy no greater than one")
        index = int(idx)
        if index != previous:
            if previous is not None and index != previous + 1:
                raise ValueError("Residue gap or out-of-order residue")
            starts.append(len(names))
            residues.append(res)
            previous = index
        if res != residues[-1]:
            raise ValueError("Conflicting residue names")
        names.append(name)
        coords.append([float(c) for c in xyz])
        if len(names) > 4096:
            raise ValueError("This example is limited to 4096 heavy atoms")
    if len(residues) < 2:
        raise ValueError("Expected at least two residues")
    coords = np.asarray(coords, dtype=np.float64)
    if not np.isfinite(coords).all() or np.max(np.abs(coords)) > 1e6:
        raise ValueError("Invalid coordinates")
    sg = coords[np.asarray(names) == "SG"]
    for i, point in enumerate(sg):
        if np.any(np.linalg.norm(sg[i + 1:] - point, axis=1) < 2.4):
            raise ValueError("Possible disulfide link is outside this example")
    return names, residues, starts + [len(names)], coords


def load_ccd(model_dir):
    """Resolve the same pinned dictionary as the public package in a fresh CLI process."""
    root = resolve_pretrained_dir(model_dir)
    _, _, directory = resolve_weights_and_ccd(root)
    cif = directory / "components.v20240608.cif"
    pkl = directory / "components.v20240608.cif.rdkit_mol.pkl"
    verify_file(cif, CIF_SHA256)
    verify_file(pkl, RDKIT_SHA256)
    os.environ["LQ_MOLECULE_CCD_CIF"] = str(cif)
    os.environ["LQ_MOLECULE_CCD_RDKIT_PKL"] = str(pkl)
    from lq_molecule.model.assembler import _ensure_vendor_path
    _ensure_vendor_path(directory)
    from protenix.data import ccd, constants
    if Path(ccd.RKDIT_MOL_PKL).resolve() != pkl.resolve():
        raise RuntimeError("Restart with a fresh process for this dictionary")
    return ccd, constants


def pack_protein(structure, ccd, constants):
    names, residues, starts, xyz = structure
    n, t = len(names), len(residues)
    token = torch.repeat_interleave(torch.arange(t), torch.tensor(np.diff(starts)))
    refs, masks, charges, bonds, local, frames = [], [], [], [], [], []
    for i, code in enumerate(residues):
        if code not in constants.PRO_STD_RESIDUES or code == "UNK":
            raise ValueError(f"Unsupported residue at position {i + 1}: {code}")
        slots = constants.RES_ATOMS_DICT[code]
        start, stop = starts[i:i + 2]
        group = names[start:stop]
        required = set(slots) - {"OXT"}
        if (len(group) != len(set(group)) or set(group) - {"OXT"} != required
                or ("OXT" in group and i != t - 1)):
            raise ValueError(f"Unexpected, duplicate or missing atoms at {code} {i + 1}")
        by_name = {v: start + j for j, v in enumerate(group)}
        frames.append([by_name[k] for k in ("N", "CA", "C")])
        info = ccd.get_ccd_ref_info(code, return_perm=False)
        indices = [info["atom_map"][k] for k in group]
        ref = info["coord"][indices]
        refs.append(ref - ref.mean(axis=0))
        masks.extend(info["mask"][indices])
        charges.extend(info["charge"][indices])
        local.extend(slots[k] for k in group)
        lookup = dict(zip(indices, range(start, stop)))
        for bond in ccd.get_component_rdkit_mol(code).GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if u in lookup and v in lookup:
                bonds.append((lookup[u], lookup[v]))
        if i:
            bonds.append((frames[i - 1][2], frames[i][0]))

    a, b = np.asarray(bonds).T
    lengths = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    if not (lengths.min() > 0.7 and lengths.max() < 2.4):
        raise ValueError("Check connectivity, discontinuities and coordinate units (angstrom)")
    adj = torch.zeros(n, n, dtype=torch.float32)
    adj[a, b] = adj[b, a] = 1
    rest = torch.tensor([constants.PRO_STD_RESIDUES[r] for r in residues])
    one = one_hot(rest, 32).float()
    numbers = {"C": 6, "N": 7, "O": 8, "S": 16}
    chars = [[ord(ch) - 32 for ch in name.ljust(4)] for name in names]
    ca = torch.tensor([k == "CA" for k in names], dtype=torch.long)
    dist = torch.tensor([k == ("CA" if residues[j] == "GLY" else "CB")
                         for k, j in zip(names, token.tolist())], dtype=torch.long)
    current = torch.tensor(xyz, dtype=torch.float32)
    valid = torch.ones(n, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.float64)

    def ids(*shape):
        return torch.zeros(shape, dtype=torch.long)

    features = dict(
        token_index=torch.arange(t), residue_index=torch.arange(1, t + 1),
        asym_id=ids(t), entity_id=ids(t), sym_id=ids(t), restype=one,
        token_bonds=torch.zeros(t, t), atom_bond_mask=adj, bond_mask=ids(n, n),
        ref_pos=torch.tensor(np.concatenate(refs), dtype=torch.float32),
        ref_mask=torch.as_tensor(np.asarray(masks), dtype=torch.long),
        ref_element=one_hot(torch.tensor([numbers[k[0]] - 1 for k in names]), 128),
        ref_charge=torch.tensor(np.asarray(charges), dtype=torch.long),
        ref_atom_name_chars=one_hot(torch.tensor(chars), 64), ref_space_uid=token,
        has_frame=ids(t) + 1, frame_atom_index=torch.tensor(frames),
        atom_to_token_idx=token, atom_to_tokatom_idx=torch.tensor(local),
        is_protein=ids(n) + 1, is_ligand=ids(n), is_dna=ids(n), is_rna=ids(n),
        resolution=torch.tensor([-1.]), mol_id=ids(n), mol_atom_index=torch.arange(n),
        entity_mol_id=ids(n), pae_rep_atom_mask=ca, plddt_m_rep_atom_mask=ca.clone(),
        distogram_rep_atom_mask=dist, modified_res_mask=ids(n),
        msa=rest[None], has_deletion=torch.zeros(1, t), deletion_value=torch.zeros(1, t),
        profile=one.clone(), deletion_mean=torch.zeros(t), template_restype=ids(4, t) + 31,
        template_all_atom_mask=torch.zeros(4, t, 37),
        template_all_atom_positions=torch.zeros(4, t, 37, 3),
        core_current_xyz=current[None], core_current_time_ns=zero,
        core_reference_xyz=current[None].clone(), core_reference_time_ns=zero.clone(),
        core_history_xyz=torch.zeros(1, 6, n, 3),
        core_history_time_ns=torch.zeros(1, 6, dtype=torch.float64),
        core_history_valid=torch.zeros(1, 6, dtype=torch.bool),
        core_atom_mask=valid[None], core_token_map=token[None],
        core_source_cadence_ns=zero + 1., core_history_dt_ns=zero + 1., core_target_dt_ns=zero + 1.,
        core_current_frame_id=ids(1), core_reference_frame_id=ids(1),
        core_history_frame_id=ids(1, 6) - 1, frame0_coordinate=current,
        frame0_coordinate_mask=valid, time_interval=1., use_time_attn=torch.tensor(True),
    )
    for field in ("prot_pair", "prot_unpair", "rna_pair", "rna_unpair"):
        features[field + "_num_alignments"] = torch.tensor(int(field == "prot_unpair"), dtype=torch.int32)
    return {"features": features, "prepare_native_static": True}


_COMMON = frozenset("""
    asym_id atom_bond_mask atom_to_tokatom_idx atom_to_token_idx bond_mask
    core_token_map core_source_cadence_ns core_history_dt_ns core_atom_mask core_current_frame_id core_current_time_ns core_current_xyz
    core_history_frame_id core_history_time_ns core_history_valid core_history_xyz
    core_reference_frame_id core_reference_time_ns core_reference_xyz core_target_dt_ns
    deletion_mean deletion_value distogram_rep_atom_mask
    entity_id entity_mol_id frame0_coordinate frame0_coordinate_mask frame_atom_index
    has_deletion has_frame is_dna is_ligand is_protein is_rna
    modified_res_mask mol_atom_index mol_id msa pae_rep_atom_mask plddt_m_rep_atom_mask
    profile prot_pair_num_alignments prot_unpair_num_alignments ref_atom_name_chars
    ref_charge ref_element ref_mask ref_pos ref_space_uid residue_index resolution
    restype rna_pair_num_alignments rna_unpair_num_alignments sym_id template_all_atom_mask
    template_all_atom_positions template_restype time_interval token_bonds token_index
    use_time_attn
""".split())


def check_output(pack):
    if set(pack) != {"features", "prepare_native_static"} or pack["prepare_native_static"] is not True:
        raise ValueError("Unexpected envelope")
    f = pack["features"]
    if set(f) != _COMMON or type(f["time_interval"]) is not float or f["time_interval"] != 1.0:
        raise ValueError("Unexpected input format")
    for key, x in f.items():
        if key == "time_interval":
            continue
        if (type(x) is not torch.Tensor or x.device.type != "cpu" or x.requires_grad
                or x.numel() * x.element_size() != x.untyped_storage().nbytes()):
            raise ValueError(f"Unexpected tensor storage for {key}")
    if (f["core_history_valid"].any() or f["core_history_xyz"].any()
            or f["core_history_time_ns"].any() or (f["core_history_frame_id"] != -1).any()
            or f["template_all_atom_positions"].any() or f["template_all_atom_mask"].any()
            or (f["template_restype"] != 31).any()
            or not torch.equal(f["msa"], f["restype"].argmax(dim=-1)[None])
            or not torch.equal(f["core_current_xyz"], f["core_reference_xyz"])
            or not torch.equal(f["core_current_xyz"][0], f["frame0_coordinate"])):
        raise ValueError("Expected one observation without external context")


def write_pack(pack, output):
    check_output(pack)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(dir=output.parent, mode="w+b", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            torch.save(pack, tmp)
            tmp.flush()
            tmp.seek(0)
            check = torch.load(tmp, weights_only=True, map_location="cpu")
            if set(check) != set(pack) or set(check["features"]) != set(pack["features"]):
                raise RuntimeError("Incomplete feature pack")
            for key, value in pack["features"].items():
                actual = check["features"][key]
                if torch.is_tensor(value):
                    if value.dtype != actual.dtype or not torch.equal(value, actual):
                        raise RuntimeError(f"Tensor readback failed for {key}")
                elif value != actual:
                    raise RuntimeError(f"Readback failed for {key}")
        # Publish only if the destination is still free.
        os.link(tmp_path, output)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New .pt file")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local model directory")
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error("Provide a local model directory")
    if args.out.suffix != ".pt" or args.out.exists():
        parser.error("Choose a new .pt output path")
    try:
        structure = read_structure(args.structure)
        pack = pack_protein(structure, *load_ccd(args.model_dir))
        write_pack(pack, args.out)
    except (ValueError, KeyError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Saved {len(structure[1])} residues, {len(structure[0])} heavy atoms to {args.out}")


if __name__ == "__main__":
    main()

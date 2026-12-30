# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the repository LICENSE.
"""LQ-Molecule 1.0.0 | Two or more standard protein chains. Requires OpenMM.

python prepare_multichain.py multichain.pdb --model-dir /path/to/model --out multichain.pt

Use a local release with weights/ and assets/ccd/ and a new output file.
Supply complete PDB or mmCIF chains with distinct IDs and consecutive numbering,
at least two residues per chain, no alternate locations or cross-links.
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
        yield from pdb_records(path, allow_chains=True)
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


def pdb_records(path, *, allow_chains=False):
    model = False
    seen = False
    ended = False
    terminated = set()
    last_chain = None
    with path.open(encoding="ascii") as stream:
        for line in stream:
            kind = line[:6].strip()
            if kind in {"SSBOND", "LINK", "CONECT"}:
                raise ValueError(f"Unsupported connectivity: {kind}")
            if kind == "MODEL":
                if model or seen:
                    raise ValueError("Provide one model only")
                model = True
            if kind == "TER" and allow_chains and seen:
                terminated.add(last_chain)
                continue
            if kind in {"TER", "ENDMDL", "END"} and seen:
                ended = True
            if kind not in {"ATOM", "HETATM"}:
                continue
            if line[17:20].strip() == "HOH":
                continue
            if ended:
                raise ValueError("Unexpected atoms after a chain or model boundary")
            if kind == "ATOM":
                last_chain = line[21:22].strip()
                if last_chain in terminated:
                    raise ValueError("Reused chain after TER")
            seen = True
            yield (kind, line[21:22].strip(), line[22:26], line[26:27].strip(),
                   line[17:20].strip(), line[12:16].strip(), line[16:17].strip(),
                   line[76:78].strip(), line[54:60],
                   [line[j:j + 8] for j in (30, 38, 46)])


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


def group_chains(rows):
    groups, names, xyz = {}, [], []
    last = None
    for record, ch, idx, ins, res, name, alt, elem, occ, point in rows:
        if res == "HOH":
            continue
        if record != "ATOM" or not ch or ch in {"?", "."}:
            raise ValueError("Expected polymer ATOM rows with explicit chain IDs")
        if ins not in {"", ".", "?"} or alt not in {"", "."}:
            raise ValueError("Resolve alternate locations and insertions first")
        if elem.upper() in {"H", "D"}:
            continue
        if (not name or elem.upper() not in {"C", "N", "O", "P", "S"}
                or elem.upper() != name[0] or not 0 < float(occ) <= 1):
            raise ValueError("Invalid heavy-atom name, element or occupancy")
        if ch != last:
            if ch in groups:
                raise ValueError("Repeated or interleaved chain")
            groups[ch] = []
            last = ch
        chain = groups[ch]
        number = int(idx)
        if not chain or number != chain[-1][0]:
            if chain and number != chain[-1][0] + 1:
                raise ValueError("Nonconsecutive residue numbers within a chain")
            chain.append((number, res, {}))
        _, label, indices = chain[-1]
        if res != label or name in indices:
            raise ValueError("Conflicting residue or duplicate atom")
        indices[name] = len(names)
        names.append(name)
        xyz.append([float(c) for c in point])
        if len(names) > 4096:
            raise ValueError("At most 4096 heavy atoms per file")
    if len(groups) < 2:
        raise ValueError("Provide at least two protein chains")
    if any(len(chain) < 2 for chain in groups.values()):
        raise ValueError("Each chain must contain at least two residues")
    coords = np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(coords).all() or np.max(np.abs(coords)) > 1e6:
        raise ValueError("Invalid coordinates")
    sg = coords[np.asarray(names) == "SG"]
    for i, point in enumerate(sg):
        if np.any(np.linalg.norm(sg[i + 1:] - point, axis=1) < 2.4):
            raise ValueError("Possible disulfide link is unsupported")
    return list(groups.values()), names, coords


def validate_residue(code, indices, constants, first, last):
    if code not in constants.PRO_STD_RESIDUES or code == 'UNK':
        raise ValueError('Only standard protein residues are accepted')
    required = set(constants.RES_ATOMS_DICT[code]) - {'OXT'}
    optional = {'OXT'} if last else set()
    if set(indices) - optional != required:
        raise ValueError('Incomplete or unexpected protein heavy atoms')

def build_topology(chains, names, coords, constants):
    from openmm.app import Topology, element
    topology = Topology()
    links = []
    for group in chains:
        chain = topology.addChain()
        for (j, (_, code, indices)) in enumerate(group):
            validate_residue(code, indices, constants, j == 0, j == len(group) - 1)
            residue = topology.addResidue(code, chain)
            for name in indices:
                topology.addAtom(name, element.get_by_symbol(name[0]), residue)
            if j:
                (left, right) = ('C', 'N')
                links.append((group[j - 1][2][left], indices[right]))
    topology.createStandardBonds()
    edges = np.asarray([(u.index, v.index) for (u, v) in topology.bonds()], dtype=int)
    if not len(edges) or len(np.unique(edges)) != len(names):
        raise ValueError('Disconnected atoms or unsupported terminal groups')
    pairs = {tuple(sorted(e)) for e in edges}
    if not all((tuple(sorted(e)) in pairs for e in links)):
        raise ValueError('Missing connection within a chain')
    lengths = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    if not (lengths.min() > 0.7 and lengths.max() < 2.4):
        raise ValueError('Check connectivity and coordinate units (angstrom)')
    return (topology, edges)

def single_frame(f, xyz, edges, dt):
    a = len(xyz)
    graph = torch.zeros(a, a, dtype=torch.long)
    (i, j) = edges.T
    graph[i, j] = graph[j, i] = 1
    current = torch.tensor(xyz, dtype=torch.float32)
    valid = torch.ones(a, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.float64)
    origin = torch.tensor([24], dtype=torch.long)
    f.update(
        bond_mask=graph,
        atom_bond_mask=graph,
        core_current_xyz=current[None],
        core_current_time_ns=zero,
        core_reference_xyz=current[None].clone(),
        core_reference_time_ns=zero.clone(),
        core_history_xyz=torch.zeros(1, 6, a, 3),
        core_history_time_ns=torch.zeros(1, 6, dtype=torch.float64),
        core_history_valid=torch.zeros(1, 6, dtype=torch.bool),
        core_atom_mask=valid[None],
        core_token_map=f['atom_to_token_idx'][None],
        core_source_cadence_ns=zero + dt,
        core_history_dt_ns=zero.clone(),
        core_target_dt_ns=zero + dt,
        core_current_frame_id=origin,
        core_reference_frame_id=origin.clone(),
        core_history_frame_id=torch.full((1, 6), -1, dtype=torch.long),
        frame0_coordinate=current.clone(),
        frame0_coordinate_mask=valid,
        time_interval=dt,
        use_time_attn=torch.tensor(True),
    )
    return {'features': f, 'prepare_native_static': True}

def pack_chains(structure, ccd, constants):
    (chains, names, coords) = structure
    (top, edges) = build_topology(chains, names, coords, constants)
    (atoms, residues) = (list(top.atoms()), list(top.residues()))
    (a, n) = (len(atoms), len(residues))

    def ids(values):
        return torch.as_tensor(np.asarray(values), dtype=torch.long)
    tok = ids([x.residue.index for x in atoms])
    asym = ids([r.chain.index for r in residues])
    seq = [tuple((code for (_, code, _) in group)) for group in chains]
    entity = ids([seq.index(seq[i]) for i in asym.tolist()])
    sym = ids([seq[:i].count(seq[i]) for i in asym.tolist()])
    rest = ids([constants.STD_RESIDUES[r.name] for r in residues])
    one = one_hot(rest, 32).float()
    local = ids([constants.RES_ATOMS_DICT[x.residue.name][x.name] for x in atoms])
    ref = np.zeros_like(coords, dtype=np.float32)
    (mask, charge) = (np.zeros(a, int), np.zeros(a, int))
    frames = []
    for group in chains:
        for (_, code, indices) in group:
            data = ccd.get_ccd_ref_info(code, return_perm=False)
            keys = ('N', 'CA', 'C')
            frames.append([indices[k] for k in keys])
            for (name, j) in indices.items():
                i = data['atom_map'][name]
                (ref[j], mask[j], charge[j]) = (data['coord'][i], data['mask'][i], data['charge'][i])
    if not np.all(mask) or not np.isfinite(ref).all():
        raise ValueError('Incomplete dictionary reference')
    rep = ids([k == 'CA' for k in names])

    def representative(code):
        return 'CA' if code == 'GLY' else 'CB'
    dist = ids([x.name == representative(x.residue.name) for x in atoms])
    if int(rep.sum()) != n or int(dist.sum()) != n:
        raise ValueError('Missing representative atoms')
    zero = torch.zeros(a, dtype=torch.long)
    f = dict(
        token_index=torch.arange(n),
        residue_index=ids([i + 1 for c in chains for i in range(len(c))]),
        asym_id=asym,
        entity_id=entity,
        sym_id=sym,
        restype=one,
        token_bonds=torch.zeros(n, n),
        ref_pos=torch.tensor(ref),
        ref_mask=ids(mask),
        ref_charge=ids(charge),
        ref_element=one_hot(ids([x.element.atomic_number for x in atoms]) - 1, 128),
        ref_atom_name_chars=one_hot(ids([[ord(c) - 32 for c in k.ljust(4)] for k in names]), 64),
        ref_space_uid=tok,
        has_frame=torch.ones(n, dtype=torch.long),
        frame_atom_index=ids(frames),
        atom_to_token_idx=tok,
        atom_to_tokatom_idx=local,
        is_protein=zero + 1,
        is_ligand=zero.clone(),
        is_dna=zero.clone(),
        is_rna=zero + 0,
        resolution=torch.tensor([0.0]),
        mol_id=asym[tok],
        mol_atom_index=ids([j for c in top.chains() for (j, _) in enumerate(c.atoms())]),
        entity_mol_id=entity[tok],
        pae_rep_atom_mask=rep,
        plddt_m_rep_atom_mask=rep.clone(),
        distogram_rep_atom_mask=dist,
        modified_res_mask=zero.clone(),
        msa=rest[None],
        has_deletion=torch.zeros(1, n),
        deletion_value=torch.zeros(1, n),
        profile=one.clone(),
        deletion_mean=torch.zeros(n),
        template_restype=torch.full((4, n), 31),
        template_all_atom_mask=torch.zeros(4, n, 37),
        template_all_atom_positions=torch.zeros(4, n, 37, 3),
    )
    for k in ('prot_pair', 'prot_unpair', 'rna_pair', 'rna_unpair'):
        count = int(k == 'prot_unpair')
        f[k + '_num_alignments'] = torch.tensor(count, dtype=torch.int32)
    return single_frame(f, coords, edges, 1.0)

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
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.model_dir.is_dir() or args.out.suffix != ".pt" or args.out.exists():
        parser.error("Choose a local model directory and a new .pt output path")
    try:
        structure = group_chains(records(args.structure))
        pack = pack_chains(structure, *load_ccd(args.model_dir))
        write_pack(pack, args.out)
    except (ValueError, KeyError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Saved {len(structure[0])} chains and {len(structure[1])} heavy atoms to {args.out}")


if __name__ == "__main__":
    main()

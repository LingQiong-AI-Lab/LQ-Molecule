# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the repository LICENSE.
"""LQ-Molecule 1.0.0 | Protein with one noncovalent ligand. Requires Biopython and RDKit.
Use one CCD-matched ligand HETATM block (3 to 80 heavy atoms).

python prepare_complex.py complex.pdb --model-dir /path/to/model --out complex.pt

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


import hashlib
import io
import math
import mmap
import re
from collections import defaultdict
from functools import lru_cache

from rdkit import Chem
from torch.nn.functional import pad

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
                                zip(col("Cartn_x"), col("Cartn_y"), col("Cartn_z")),
                                col("pdbx_formal_charge", "?"))):
        kind, chain, ins, res, name, alt, elem, occ, xyz, charge = row
        if res == "HOH":
            continue
        if chain in {"", ".", "?"} or alt not in {"", "."} or ins not in {"", ".", "?"}:
            raise ValueError("Check chain IDs, alternate locations and insertions")
        seq = labels[i] if labels[i] not in {"", ".", "?"} else authors[i]
        yield (kind, chain, seq, "", res, name, "", elem, occ, xyz, charge)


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
                   [line[j:j + 8] for j in (30, 38, 46)], line[78:80].strip())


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
    if not groups:
        raise ValueError("Missing ATOM records")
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


def pack_protein(structure, ccd, constants, *, chain_starts=(0,)):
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
                or ("OXT" in group and i != t - 1 and i + 1 not in chain_starts)):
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
        if i not in chain_starts:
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


@lru_cache(maxsize=2)
def _offsets(path, identity):
    """Index a trusted CCD once per file revision, retaining offsets, not CIF bodies."""
    offsets = {}
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        first = 0 if mm[:5] == b"data_" else mm.find(b"\ndata_") + 1
        if not first and mm[:5] != b"data_":
            raise ValueError("CCD_BAD_FILE")
        while True:
            nxt = mm.find(b"\ndata_", first + 5)
            code = mm[first+5:first+21].split()[0].upper()
            if re.fullmatch(rb"[A-Z0-9]{1,5}", code):
                if code in offsets:
                    raise ValueError("CCD_DUPLICATE_BLOCK")
                offsets[code] = (first, len(mm) if nxt == -1 else nxt+1)
            if nxt == -1:
                break
            first = nxt + 1
    return offsets


def _read_block(ccd, code):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    path = Path(ccd).resolve(strict=True)
    st = path.stat()
    bounds = _offsets(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)).get(code.encode())
    if not bounds:
        raise ValueError("CCD_NOT_FOUND:" + code)
    start, end = bounds
    if end-start > 8*1024*1024:
        raise ValueError("CCD_BLOCK_TOO_LARGE")
    with path.open("rb") as handle:
        handle.seek(start)
        raw = handle.read(end-start)
    fields = MMCIF2Dict(io.StringIO(raw.decode("utf-8")))
    if fields.get("_chem_comp.id") != [code] or fields.get("_chem_comp.pdbx_release_status", ["REL"]) != ["REL"]:
        raise ValueError("CCD_UNRELEASED_OR_WRONG_ID")
    if fields.get("_chem_comp.type", [""])[0].upper() != "NON-POLYMER":
        raise ValueError("NONPOLYMER_REQUIRED")
    return fields, hashlib.sha256(raw).hexdigest()


def _rows(fields, prefix, names):
    columns = [fields.get(prefix + field, []) for field in names]
    if not columns[0] or len(set(map(len, columns))) != 1:
        raise ValueError("CCD_MISSING_OR_INVALID_COLUMNS:" + prefix)
    return zip(*columns)


def _parse_charge(value) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"[+-]?[0-9]+", value):
        raise ValueError("Missing or invalid CCD formal charge")
    return int(value)


def load_ligand(lines, ccd: Path) -> Chem.Mol:
    code = lines[0][4]
    if not re.fullmatch(r"[A-Z0-9]{1,5}", code) or len({r[1:5] for r in lines}) != 1:
        raise ValueError("LIGAND_MULTIPLE_OR_INVALID_ID")
    fields, digest = _read_block(ccd, code)
    atom_fields = ("atom_id", "type_symbol", "charge", "pdbx_stereo_config")
    atoms = {}
    for row, (name, element, charge, stereo) in enumerate(_rows(fields, "_chem_comp_atom.", atom_fields)):
        if name in atoms or element.upper() not in {"H","C","N","O","S","P","F","CL","BR","I"}:
            raise ValueError("CCD_DUPLICATE_OR_UNSUPPORTED_ELEMENT:" + name)
        atoms[name] = (element.capitalize(), _parse_charge(charge), stereo, row)
    names = [r[5] for r in lines]
    index = {k:i for i,k in enumerate(names)}
    heavy = {k for k, v in atoms.items() if v[0] != "H"}
    if len(index) != len(names) or set(index) != heavy:
        raise ValueError(f"CCD_HEAVY_NAME_MISMATCH:{code}:missing={sorted(heavy-set(index))},extra={sorted(set(index)-heavy)}")
    xyz = np.asarray([r[9] for r in lines], dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("LIGAND_NONFINITE")
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(names))
    conf.Set3D(True)
    centers, double_stereo = {}, {}
    for i, (name, line) in enumerate(zip(names,lines)):
        element, charge, stereo, row = atoms[name]
        if line[7].capitalize() != element:
            raise ValueError("CCD_ELEMENT_MISMATCH:" + name)
        q = line[10]
        if q not in {"", ".", "?"}:
            if re.fullmatch(r"[0-9][+-]", q):
                q = q[::-1]
            if int(q) != charge:
                raise ValueError("CCD_FORMAL_CHARGE_MISMATCH:" + name)
        atom = Chem.Atom(element)
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(charge)
        atom.SetProp("ccd_name", name)
        rw.AddAtom(atom)
        conf.SetAtomPosition(i,xyz[i].tolist())
        if stereo in ("R","S"):
            centers[i] = stereo
    rw.AddConformer(conf)
    attached = defaultdict(list)
    orders = {"SING":Chem.BondType.SINGLE, "DOUB":Chem.BondType.DOUBLE,
              "TRIP":Chem.BondType.TRIPLE, "AROM":Chem.BondType.AROMATIC}
    edges = set()
    for a,b,order,stereo in _rows(fields,"_chem_comp_bond.",("atom_id_1","atom_id_2","value_order","pdbx_stereo_config")):
        pair = tuple(sorted((a,b)))
        if a == b or a not in atoms or b not in atoms or pair in edges or order not in orders:
            raise ValueError("CCD_INVALID_BOND:" + str(pair))
        edges.add(pair)
        if a not in index or b not in index:
            if a not in index:
                a,b = b,a
            if a not in index or atoms[b][:2]!=("H",0) or order!="SING":
                raise ValueError("CCD_INVALID_HYDROGEN")
            attached[a].append(b)
            continue
        i,j = index[a],index[b]
        if not .85 < math.dist(xyz[i],xyz[j]) < 2.45:
            raise ValueError("CCD_BOND_LENGTH:" + str(pair))
        rw.AddBond(i,j,orders[order])
        if stereo in ("E","Z"):
            double_stereo[i,j] = stereo
    if sorted(h for group in attached.values() for h in group) != sorted(set(atoms)-heavy):
        raise ValueError("CCD_HYDROGEN_MISMATCH")
    for i,name in enumerate(names):
        rw.GetAtomWithIdx(i).SetNumExplicitHs(len(attached[name]))
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("CCD_DISCONNECTED_OR_RADICAL")
    total = fields.get("_chem_comp.pdbx_formal_charge", [])
    if len(total) != 1 or Chem.GetFormalCharge(mol) != _parse_charge(total[0]):
        raise ValueError("CCD_CHARGE_SUM")
    if any(mol.GetAtomWithIdx(i).GetFormalCharge() != atoms[name][1] for i,name in enumerate(names)):
        raise ValueError("CCD_SANITIZE_CHANGED_CHARGE")
    mol = Chem.AddHs(mol,addCoords=True)
    if mol.GetNumAtoms()!=len(atoms) or not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError("CCD_HYDROGEN_PLACEMENT")
    for i,name in enumerate(names):
        atom = mol.GetAtomWithIdx(i)
        h_atoms = [a for a in atom.GetNeighbors() if a.GetAtomicNum()==1]
        if len(h_atoms)!=len(attached[name]):
            raise ValueError("CCD_HYDROGEN_COUNT:"+name)
        for h,label in zip(h_atoms,attached[name]):
            h.SetProp("ccd_name",label)
    Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=True)
    Chem.AssignCIPLabels(mol,maxRecursiveIterations=1000000)
    def require_cip(obj, expected):
        if not obj.HasProp("_CIPCode") or obj.GetProp("_CIPCode") != expected:
            raise ValueError("CCD_STEREO_MISMATCH:" + code)
    for i,expected in centers.items():
        require_cip(mol.GetAtomWithIdx(i),expected)
    for (i,j),expected in double_stereo.items():
        require_cip(mol.GetBondBetweenAtoms(i,j),expected)
    mol.SetProp("ccd_id",code)
    mol.SetProp("ccd_sha256",digest)
    return mol


def _frames(n, offset):
    # No ligand reference conformer. Indices are placeholders with invalid frames.
    centre = torch.arange(offset, offset + n)
    return torch.stack((torch.full_like(centre, offset), centre,
                        torch.full_like(centre, offset + 1)), dim=1)


def _append(f, protein_xyz, mol, ccd: Path) -> dict:
    if not mol.HasProp("ccd_id") or not mol.HasProp("ccd_sha256"):
        raise ValueError("CCD_PROVENANCE_REQUIRED")
    _, digest = _read_block(ccd, mol.GetProp("ccd_id"))
    if digest != mol.GetProp("ccd_sha256"):
        raise ValueError("CCD_CHANGED_SINCE_MAPPING")
    atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    n = len(atoms)
    if not 3 <= n <= 80 or [a.GetIdx() for a in atoms] != list(range(n)):
        raise ValueError("LIGAND_HEAVY_ATOM_ORDER")
    names = [a.GetProp("ccd_name").upper() for a in atoms]
    if len(set(names)) != n or any(not 1 <= len(k) <= 4 or
                                   any(not 33 <= ord(c) <= 95 for c in k) for k in names):
        raise ValueError("LIGAND_NAME_ENCODING")
    xyz = np.asarray(mol.GetConformer().GetPositions()[:n], dtype=np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("LIGAND_COORDINATES_INVALID")
    protein_xyz = np.asarray(protein_xyz, dtype=np.float32)
    a, t = len(protein_xyz), len(f["token_index"])
    if a != len(f["atom_to_token_idx"]) or not np.isfinite(protein_xyz).all():
        raise ValueError("PROTEIN_COORDINATE_MISMATCH")
    nearest = min(np.linalg.norm(protein_xyz - point, axis=1).min() for point in xyz)
    if nearest < 1.9:
        raise ValueError("Possible covalent attachment or severe overlap")
    if nearest > 8:
        raise ValueError("Check that the two inputs share the same coordinate system")
    frame = _frames(n, a)
    unk = torch.full((n,), 20, dtype=torch.long)
    ligand_tokens = torch.arange(t, t+n)
    chain = int(f["asym_id"].max()) + 1
    entity = int(f["entity_id"].max()) + 1

    def append(key, rows):
        old = f[key]
        f[key] = torch.cat((old, torch.as_tensor(rows, dtype=old.dtype)), 0)

    for name, value in {
        "is_ligand": 1, "is_protein": 0, "is_dna": 0, "is_rna": 0,
        "pae_rep_atom_mask": 1, "distogram_rep_atom_mask": 1, "plddt_m_rep_atom_mask": 0,
        "modified_res_mask": 0, "atom_to_tokatom_idx": 0, "ref_mask": 0, "ref_space_uid": t,
        "mol_id": entity, "entity_mol_id": entity, "asym_id": chain, "entity_id": entity,
        "residue_index": t + 1, "sym_id": 0, "deletion_mean": 0, "frame0_coordinate_mask": True,
    }.items():
        append(name, f[name].new_full((n,), value))
    append("token_index", ligand_tokens)
    append("atom_to_token_idx", ligand_tokens)
    append("mol_atom_index", torch.arange(n))
    append("ref_pos", torch.zeros(n, 3))
    append("ref_charge", torch.zeros(n))
    append("ref_element", one_hot(torch.tensor([x.GetAtomicNum()-1 for x in atoms]), 128))
    append("ref_atom_name_chars", one_hot(torch.tensor(
        [[ord(c)-32 for c in k.ljust(4)] for k in names]), 64))
    append("has_frame", torch.zeros(n))
    append("frame_atom_index", frame)
    # Non-polymer token columns are UNK, not paired hits, gaps or padding.
    for key in ("restype", "profile"):
        append(key, one_hot(unk, 32))
    for key in ("msa", "has_deletion", "deletion_value", "template_restype"):
        f[key] = pad(f[key], (0, n), value={"msa":20, "template_restype":31}.get(key, 0))
    f["template_all_atom_mask"] = pad(f["template_all_atom_mask"], (0, 0, 0, n))
    f["template_all_atom_positions"] = pad(f["template_all_atom_positions"], (0, 0, 0, 0, 0, n))

    # Atom and token masks are binary. Bond multiplicity lives in the CCD
    # chemistry record.
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if b.GetBeginAtomIdx() < n and b.GetEndAtomIdx() < n]
    if not edges:
        raise ValueError("LIGAND_GRAPH_EMPTY")
    u, v = torch.tensor(edges, dtype=torch.long).T
    for key, offset in (("atom_bond_mask", a), ("token_bonds", t)):
        matrix = pad(f[key], (0, n, 0, n))
        matrix[u+offset, v+offset] = matrix[v+offset, u+offset] = 1
        f[key] = matrix
    # Only cross-links belong in bond_mask. This example excludes covalent ligands.
    f["bond_mask"] = torch.zeros(a+n, a+n, dtype=torch.long)
    f["prot_unpair_num_alignments"].zero_()
    append("frame0_coordinate", xyz)
    f["core_current_xyz"] = f["frame0_coordinate"][None]
    f["core_reference_xyz"] = f["core_current_xyz"].clone()
    f["core_atom_mask"] = f["frame0_coordinate_mask"][None]
    f["core_token_map"] = f["atom_to_token_idx"][None]
    f["core_history_xyz"] = torch.zeros(1, 6, a+n, 3)
    if (not torch.equal(f["atom_to_token_idx"][f["is_ligand"].bool()], ligand_tokens)
            or int(f["pae_rep_atom_mask"].sum()) != t+n
            or int(f["token_bonds"][t:,:].sum()) != 2*len(edges)
            or not torch.equal(f["atom_bond_mask"][a:,a:], f["token_bonds"][t:,t:])):
        raise ValueError("LIGAND_MAPPING_INCONSISTENT")
    return f


def pack_complex(structure, mol, ccd, constants):
    chains, names, xyz = structure
    if len(names) + mol.GetNumHeavyAtoms() > 4096:
        raise ValueError("At most 4096 heavy atoms per complex")
    sg = xyz[np.asarray(names) == "SG"]
    if any(np.any(np.linalg.norm(sg[i + 1:] - x, axis=1) < 2.4) for i, x in enumerate(sg)):
        raise ValueError("Disulfides are unsupported")
    codes, starts, breaks, asym, numbers, atom_ids = [], [], [], [], [], []
    sequences = [tuple(code for _, code, _ in chain) for chain in chains]
    entities = list(dict.fromkeys(sequences))
    next_atom = defaultdict(int)
    for chain_id, chain in enumerate(chains):
        breaks.append(len(codes))
        entity = entities.index(sequences[chain_id])
        for j, (number, code, indices) in enumerate(chain):
            if code not in constants.PRO_STD_RESIDUES or code == "UNK":
                raise ValueError("Expected standard amino acids")
            codes.append(code)
            starts.append(min(indices.values()))
            asym.append(chain_id)
            numbers.append(j + 1)
            offset = next_atom[entity]
            next_atom[entity] += len(indices)
            atom_ids.extend(range(offset, offset + len(indices)))
    protein = (names, codes, starts + [len(names)], xyz)
    f = pack_protein(protein, ccd, constants, chain_starts=breaks)["features"]
    f["residue_index"] = torch.tensor(numbers)
    f["asym_id"] = torch.tensor(asym)
    f["entity_id"] = torch.tensor([entities.index(sequences[i]) for i in asym])
    f["sym_id"] = torch.tensor([sequences[:i].count(sequences[i]) for i in asym])
    tok = f["atom_to_token_idx"]
    f["mol_id"] = f["entity_id"][tok]
    f["entity_mol_id"] = f["entity_id"][tok]
    f["mol_atom_index"] = torch.tensor(atom_ids)
    features = _append(f, xyz, mol, Path(ccd.COMPONENTS_FILE))
    return {"features": features, "prepare_native_static": True}


def read_complex(path):
    protein, lines = [], []
    for row in records(path):
        if row[0] == "HETATM":
            if row[7].upper() in {"H", "D"}:
                raise ValueError("Remove hydrogen atoms from the ligand first")
            if row[3] or row[6] or not 0 < float(row[8]) <= 1:
                raise ValueError("Expected an unambiguous ligand")
            lines.append(row)
        else:
            protein.append(row[:10])
    if not 3 <= len(lines) <= 80:
        raise ValueError("Supply one ligand with 3 to 80 heavy atoms")
    structure = group_chains(protein)
    return structure, lines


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
        structure, lines = read_complex(args.structure)
        ccd, constants = load_ccd(args.model_dir)
        mol = load_ligand(lines, Path(ccd.COMPONENTS_FILE))
        pack = pack_complex(structure, mol, ccd, constants)
        write_pack(pack, args.out)
    except (ValueError, KeyError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Saved {len(structure[0])} protein chains and {len(lines)} ligand atoms to {args.out}")


if __name__ == "__main__":
    main()

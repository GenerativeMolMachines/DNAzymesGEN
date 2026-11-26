#!/usr/bin/env python3
"""
screen_dnazyme_all_v4.py

Screen ALL AF3 DNAzyme–RNA predictions without excluding any filename group.

Important interpretation of filename metadata
---------------------------------------------
Example:
    mfe_t1_site1_target_2_123_mg_model-0.cif

The script keeps:
    t1                -> design-group label from the filename
    site1             -> cleavage-site label
    target_2          -> RNA target actually modeled

No "cognate/cross-target" classification is made and NO model is skipped
because of a combination of these labels.

The actual RNA identity is verified from chain B sequence.

Cleavage-site mapping used for geometric measurements
------------------------------------------------------
target_1 / EIF3C:
    site1 -> G15|U16
    site2 -> G45|U46

target_2 / KRAS G12V:
    site1 -> G30|U31
    site2 -> G15|U16

Note:
- There is no requirement that a t2_site2 design group exists.
- A file containing target_2 and the site2 label can still be evaluated at
  target_2 G15|U16 if such a filename is present.
- The script does not infer biological equivalence from the t1/t2 label.

Primary local cleavage-site descriptors
---------------------------------------
Attacking nucleophile:
    O2' of the upstream RNA residue

Scissile phosphorus:
    P of the downstream RNA residue

Leaving-group oxygen:
    O5' of the downstream RNA residue

Operational geometry filters:
    permissive:
        O2'-P <= 4.0 A
        O2'-P-O5' >= 140 deg

    strict:
        O2'-P <= 3.6 A
        O2'-P-O5' >= 150 deg

These are local in-line-like reaction-geometry descriptors. They do not imply
that the complete catalytic center is assembled.

Additional exploratory descriptors
----------------------------------
- nearest DNA G:N1 to attacking RNA O2'
- nearest DNA G:O6 to the explicitly modeled divalent cation
- cation distances to P, O5', O2', and nonbridging phosphate O atoms

Nearest DNA guanines are NOT automatically assigned as canonical 8-17 G13/G6.

Models generated without an explicitly specified cation
--------------------------------------------------------
Filename condition "apo" is accepted for compatibility with existing files,
but the output terminology is:
    no_explicit_cation

No metal-based metric is scored as positive/negative for those structures;
metal fields are left blank (NA in pandas), rather than forced to zero.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

try:
    import gemmi
except ImportError:
    sys.exit("ERROR: gemmi is required. Install it with: pip install gemmi")


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

PERMISSIVE_O2P_MAX = 4.0
PERMISSIVE_ANGLE_MIN = 140.0

STRICT_O2P_MAX = 3.6
STRICT_ANGLE_MIN = 150.0

EXPLORATORY_NEAREST_G_N1_MAX = 4.0
METAL_DIRECT_O_MAX = 3.0
METAL_NEAR_P_MAX = 6.0

METALS = {"MG", "ZN", "MN", "CA"}

ATOM_ALIASES = {
    "O2PRIME": ["O2'", "O2*", "O2’"],
    "O5PRIME": ["O5'", "O5*", "O5’"],
    "P": ["P"],
    "N1": ["N1"],
    "O6": ["O6"],
    "PHOSPHATE_O": ["OP1", "OP2", "O1P", "O2P"],
}

RESIDUE_TO_BASE = {
    "A": "A", "C": "C", "G": "G", "U": "U", "T": "U",
    "RA": "A", "RC": "C", "RG": "G", "RU": "U",
    "DA": "A", "DC": "C", "DG": "G", "DT": "U",
    "ADE": "A", "CYT": "C", "GUA": "G", "URI": "U", "THY": "U",
}


# ---------------------------------------------------------------------------
# RNA targets and cleavage sites
# ---------------------------------------------------------------------------

TARGET_SEQUENCES = {
    "target_1": "UAAACCACACCUCAGUCACUAAAGGUCUGUUUAAAGUUGUUCUGGUUGAUUGCUUGUU",
    "target_2": "CUGAAUAUAAACUUGUGGUAGUUGGAGCUGUUGGCGUAGGCAAGAGUGCCUUGACGAUAC",
}

TARGET_DESCRIPTIONS = {
    "target_1": "EIF3C RNA target",
    "target_2": "KRAS G12V RNA target",
}

# Site identity is determined from the RNA actually present in chain B
# together with the site label in the filename.
SITE_MAP = {
    ("target_1", "site1"): (15, 16, "EIF3C site1"),
    ("target_1", "site2"): (45, 46, "EIF3C site2"),
    ("target_2", "site1"): (30, 31, "KRAS G12V site1"),
    ("target_2", "site2"): (15, 16, "KRAS G12V secondary GU site"),
}


# ---------------------------------------------------------------------------
# Filename metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FileMeta:
    strategy: str
    design_group: str
    site_label: str
    target_from_name: str
    design_id: str
    condition_raw: str
    model_index: str


# Examples accepted:
# mfe_t1_site1_target_2_123_zn_model-0.cif
# eds_t1_site1_target_1_39_apo_model-3.cif
#
# "apo" is accepted only as a legacy filename token. In output it is reported
# as "no_explicit_cation".
FILENAME_RE = re.compile(
    r"^(?P<strategy>[^_]+)_"
    r"(?P<design_group>t[12])_"
    r"(?P<site_label>site[12])_"
    r"(?P<target_from_name>target_[12])_"
    r"(?P<design_id>[^_]+)_"
    r"(?P<condition_raw>apo|none|noion|ca|mg|mn|zn)_"
    r"model-(?P<model_index>\d+)"
    r"\.(?:cif|mmcif)$",
    re.IGNORECASE,
)


def parse_filename(path: Path) -> FileMeta:
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(
            "Filename does not match expected pattern:\n"
            "  <strategy>_t1|t2_site1|site2_target_1|target_2_"
            "<design_id>_<apo|none|noion|ca|mg|mn|zn>_model-<n>.cif"
        )

    d = {k: v.lower() for k, v in m.groupdict().items()}
    return FileMeta(**d)


# ---------------------------------------------------------------------------
# Structural containers
# ---------------------------------------------------------------------------

@dataclass
class AtomRef:
    chain: str
    resi: str
    resn: str
    atom: str
    element: str
    pos: gemmi.Position

    @property
    def label(self) -> str:
        return f"{self.chain}:{self.resn}{self.resi}:{self.atom}"


@dataclass
class GeometryResult:
    o2: AtomRef
    p: AtomRef
    o5: AtomRef

    o2p: float
    angle: float

    nearest_g_n1: Optional[AtomRef]
    nearest_g_n1_o2: Optional[float]

    metal: Optional[AtomRef]
    metal_p: Optional[float]
    metal_o5: Optional[float]
    metal_o2: Optional[float]
    metal_op_min: Optional[float]

    nearest_g_o6_to_metal: Optional[AtomRef]
    metal_g_o6: Optional[float]

    permissive: bool
    strict: bool
    nearest_g_n1_le_4A: bool

    # None means "not applicable / no explicit cation".
    metal_p_le_6A: Optional[bool]
    metal_op_le_3A: Optional[bool]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def dist(a: gemmi.Position, b: gemmi.Position) -> float:
    return a.dist(b)


def angle_deg(a: gemmi.Position, b: gemmi.Position, c: gemmi.Position) -> float:
    """Return angle A-B-C in degrees."""
    v1 = (a.x - b.x, a.y - b.y, a.z - b.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)

    dot = sum(x * y for x, y in zip(v1, v2))
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))

    if n1 == 0.0 or n2 == 0.0:
        return float("nan")

    cosang = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cosang))


def residue_id(residue) -> str:
    return str(residue.seqid)


def residue_base(residue) -> str:
    return RESIDUE_TO_BASE.get(residue.name.strip().upper(), "X")


def find_chain(model, chain_id: str):
    for chain in model:
        if chain.name == chain_id:
            return chain
    return None


def iter_nucleic_residues(chain) -> list:
    out = []

    for residue in chain:
        base = residue_base(residue)
        atom_names = {atom.name.strip() for atom in residue}

        if base != "X" or {"C1'", "C1*"}.intersection(atom_names):
            out.append(residue)

    return out


def chain_sequence(residues: list) -> str:
    return "".join(residue_base(r) for r in residues)


def atom_from_residue(
    chain_name: str,
    residue,
    aliases: Iterable[str],
) -> Optional[AtomRef]:

    aliases = set(aliases)

    for atom in residue:
        if atom.name.strip() in aliases:
            return AtomRef(
                chain=chain_name,
                resi=residue_id(residue),
                resn=residue.name.strip(),
                atom=atom.name.strip(),
                element=atom.element.name.upper(),
                pos=atom.pos,
            )

    return None


def atoms_from_residue(
    chain_name: str,
    residue,
    aliases: Iterable[str],
) -> list[AtomRef]:

    aliases = set(aliases)
    out = []

    for atom in residue:
        if atom.name.strip() in aliases:
            out.append(
                AtomRef(
                    chain=chain_name,
                    resi=residue_id(residue),
                    resn=residue.name.strip(),
                    atom=atom.name.strip(),
                    element=atom.element.name.upper(),
                    pos=atom.pos,
                )
            )

    return out


def is_guanine(residue) -> bool:
    return residue.name.strip().upper() in {"G", "RG", "DG", "GUA"}


def dna_guanine_atoms(chain, atom_key: str) -> list[AtomRef]:
    out = []

    if chain is None:
        return out

    for residue in chain:
        if not is_guanine(residue):
            continue

        atom = atom_from_residue(
            chain.name,
            residue,
            ATOM_ALIASES[atom_key],
        )

        if atom is not None:
            out.append(atom)

    return out


def metal_atoms(chain) -> list[AtomRef]:
    out = []

    if chain is None:
        return out

    for residue in chain:
        for atom in residue:
            elem = atom.element.name.upper()
            atom_name = atom.name.strip().upper()
            res_name = residue.name.strip().upper()

            if elem in METALS or atom_name in METALS or res_name in METALS:
                out.append(
                    AtomRef(
                        chain=chain.name,
                        resi=residue_id(residue),
                        resn=residue.name.strip(),
                        atom=atom.name.strip(),
                        element=elem,
                        pos=atom.pos,
                    )
                )

    return out


def closest_atom(target: AtomRef, atoms: list[AtomRef]):
    if not atoms:
        return None, None

    best = min(
        atoms,
        key=lambda atom: dist(target.pos, atom.pos),
    )

    return best, dist(target.pos, best.pos)


# ---------------------------------------------------------------------------
# RNA target and site verification
# ---------------------------------------------------------------------------

def infer_target_from_sequence(seq: str) -> str:
    matches = [
        key
        for key, expected in TARGET_SEQUENCES.items()
        if seq == expected
    ]

    if len(matches) != 1:
        expected_text = "\n".join(
            f"  {key} ({len(value)} nt): {value}"
            for key, value in TARGET_SEQUENCES.items()
        )

        raise ValueError(
            "Chain B does not exactly match a known full RNA target.\n"
            f"Observed ({len(seq)} nt): {seq}\n"
            f"Expected:\n{expected_text}"
        )

    return matches[0]


def get_site_spec(
    target_from_sequence: str,
    site_label: str,
):
    key = (target_from_sequence, site_label)

    if key not in SITE_MAP:
        raise ValueError(
            f"No cleavage-site mapping defined for "
            f"{target_from_sequence}/{site_label}."
        )

    upstream_pos, downstream_pos, description = SITE_MAP[key]

    seq = TARGET_SEQUENCES[target_from_sequence]
    upstream_base = seq[upstream_pos - 1]
    downstream_base = seq[downstream_pos - 1]

    return {
        "target": target_from_sequence,
        "site_label": site_label,
        "upstream_pos": upstream_pos,
        "downstream_pos": downstream_pos,
        "upstream_base": upstream_base,
        "downstream_base": downstream_base,
        "junction": (
            f"{upstream_base}{upstream_pos}|"
            f"{downstream_base}{downstream_pos}"
        ),
        "description": description,
    }


# ---------------------------------------------------------------------------
# Geometry evaluation
# ---------------------------------------------------------------------------

def evaluate_geometry(
    dna_chain,
    rna_chain,
    metal_chain,
    rna_residues: list,
    site_spec: dict,
    args,
) -> GeometryResult:

    up_pos = site_spec["upstream_pos"]
    down_pos = site_spec["downstream_pos"]

    up = rna_residues[up_pos - 1]
    down = rna_residues[down_pos - 1]

    observed = (residue_base(up), residue_base(down))
    expected = (
        site_spec["upstream_base"],
        site_spec["downstream_base"],
    )

    if observed != expected:
        raise ValueError(
            f"Fixed site mismatch: expected "
            f"{site_spec['junction']}, "
            f"observed {observed[0]}|{observed[1]}."
        )

    o2 = atom_from_residue(
        rna_chain.name,
        up,
        ATOM_ALIASES["O2PRIME"],
    )
    p = atom_from_residue(
        rna_chain.name,
        down,
        ATOM_ALIASES["P"],
    )
    o5 = atom_from_residue(
        rna_chain.name,
        down,
        ATOM_ALIASES["O5PRIME"],
    )

    missing = []

    if o2 is None:
        missing.append("upstream O2'")
    if p is None:
        missing.append("downstream P")
    if o5 is None:
        missing.append("downstream O5'")

    if missing:
        raise ValueError(
            "Required cleavage-site atoms are missing: "
            + ", ".join(missing)
        )

    o2p = dist(o2.pos, p.pos)
    angle = angle_deg(o2.pos, p.pos, o5.pos)

    # Exploratory nearest DNA guanine N1.
    nearest_g_n1, nearest_g_n1_o2 = closest_atom(
        o2,
        dna_guanine_atoms(dna_chain, "N1"),
    )

    # Explicitly modeled metal nearest to the scissile P.
    all_metals = metal_atoms(metal_chain)
    metal, metal_p = closest_atom(p, all_metals)

    metal_o5 = (
        dist(metal.pos, o5.pos)
        if metal is not None
        else None
    )
    metal_o2 = (
        dist(metal.pos, o2.pos)
        if metal is not None
        else None
    )

    scissile_op = atoms_from_residue(
        rna_chain.name,
        down,
        ATOM_ALIASES["PHOSPHATE_O"],
    )

    metal_op_min = None

    if metal is not None and scissile_op:
        metal_op_min = min(
            dist(metal.pos, atom.pos)
            for atom in scissile_op
        )

    # Exploratory nearest DNA guanine O6 to explicitly modeled metal.
    nearest_g_o6_to_metal = None
    metal_g_o6 = None

    if metal is not None:
        nearest_g_o6_to_metal, metal_g_o6 = closest_atom(
            metal,
            dna_guanine_atoms(dna_chain, "O6"),
        )

    permissive = (
        o2p <= args.permissive_o2p_max
        and angle >= args.permissive_angle_min
    )

    strict = (
        o2p <= args.strict_o2p_max
        and angle >= args.strict_angle_min
    )

    nearest_g_n1_le_4A = (
        nearest_g_n1_o2 is not None
        and nearest_g_n1_o2 <= args.nearest_g_n1_max
    )

    # Metal filters are NA if no explicit metal is present.
    metal_p_le_6A = None
    metal_op_le_3A = None

    if metal is not None:
        metal_p_le_6A = (
            metal_p is not None
            and metal_p <= args.metal_p_max
        )

        metal_op_le_3A = (
            metal_op_min is not None
            and metal_op_min <= args.metal_direct_o_max
        )

    return GeometryResult(
        o2=o2,
        p=p,
        o5=o5,
        o2p=o2p,
        angle=angle,
        nearest_g_n1=nearest_g_n1,
        nearest_g_n1_o2=nearest_g_n1_o2,
        metal=metal,
        metal_p=metal_p,
        metal_o5=metal_o5,
        metal_o2=metal_o2,
        metal_op_min=metal_op_min,
        nearest_g_o6_to_metal=nearest_g_o6_to_metal,
        metal_g_o6=metal_g_o6,
        permissive=permissive,
        strict=strict,
        nearest_g_n1_le_4A=nearest_g_n1_le_4A,
        metal_p_le_6A=metal_p_le_6A,
        metal_op_le_3A=metal_op_le_3A,
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def fmt(value, digits=3):
    return "" if value is None else round(value, digits)


def bool_or_blank(value: Optional[bool]):
    if value is None:
        return ""
    return int(value)


def condition_class(condition_raw: str) -> str:
    if condition_raw in {"apo", "none", "noion"}:
        return "no_explicit_cation"
    return "explicit_divalent_cation"


def expected_metal_symbol(condition_raw: str) -> str:
    mapping = {
        "ca": "CA",
        "mg": "MG",
        "mn": "MN",
        "zn": "ZN",
    }
    return mapping.get(condition_raw, "")


def make_row(
    path: Path,
    meta: FileMeta,
    dna_seq: str,
    rna_seq: str,
    target_from_sequence: str,
    site_spec: dict,
    g: GeometryResult,
):
    cclass = condition_class(meta.condition_raw)

    # Check whether a metal found in chain C is consistent with filename.
    expected_metal = expected_metal_symbol(meta.condition_raw)
    observed_metal = g.metal.element if g.metal is not None else ""

    if cclass == "no_explicit_cation":
        metal_status = (
            "unexpected_metal_present"
            if g.metal is not None
            else "not_applicable"
        )
    else:
        if g.metal is None:
            metal_status = "expected_metal_missing"
        elif observed_metal == expected_metal:
            metal_status = "expected_metal_found"
        else:
            metal_status = (
                f"metal_mismatch_expected_{expected_metal}"
                f"_observed_{observed_metal}"
            )

    return {
        "file": path.name,
        "strategy": meta.strategy,

        # Kept as neutral filename metadata.
        "design_group": meta.design_group,
        "site_label": meta.site_label,
        "design_id": meta.design_id,

        "target_from_name": meta.target_from_name,
        "target_from_sequence": target_from_sequence,
        "target_description": TARGET_DESCRIPTIONS[target_from_sequence],
        "filename_target_matches_sequence": int(
            meta.target_from_name == target_from_sequence
        ),

        "condition_raw": meta.condition_raw,
        "condition_class": cclass,
        "model_index": meta.model_index,

        "chain_A_sequence": dna_seq,
        "chain_B_sequence": rna_seq,

        "cleavage_site": site_spec["junction"],
        "cleavage_site_description": site_spec["description"],
        "cleavage_upstream_pos": site_spec["upstream_pos"],
        "cleavage_downstream_pos": site_spec["downstream_pos"],

        "O2_atom": g.o2.label,
        "P_atom": g.p.label,
        "O5_atom": g.o5.label,

        "O2_P_A": fmt(g.o2p),
        "O2_P_O5_deg": fmt(g.angle, 2),

        "geometry_permissive": int(g.permissive),
        "geometry_strict": int(g.strict),

        # Exploratory; not canonical G13.
        "nearest_DNA_G_N1": (
            g.nearest_g_n1.label
            if g.nearest_g_n1 is not None
            else ""
        ),
        "nearest_DNA_G_N1_O2_A": fmt(g.nearest_g_n1_o2),
        "nearest_DNA_G_N1_le_4A": int(g.nearest_g_n1_le_4A),

        "metal_status": metal_status,
        "metal": (
            g.metal.label
            if g.metal is not None
            else ""
        ),
        "metal_P_A": fmt(g.metal_p),
        "metal_O5_A": fmt(g.metal_o5),
        "metal_O2_A": fmt(g.metal_o2),
        "metal_scissile_OP_A": fmt(g.metal_op_min),

        # Blank for no-explicit-cation structures.
        "metal_P_le_6A": bool_or_blank(g.metal_p_le_6A),
        "metal_scissile_OP_le_3A": bool_or_blank(g.metal_op_le_3A),

        # Exploratory; not canonical G6.
        "nearest_DNA_G_O6_to_metal": (
            g.nearest_g_o6_to_metal.label
            if g.nearest_g_o6_to_metal is not None
            else ""
        ),
        "metal_nearest_DNA_G_O6_A": fmt(g.metal_g_o6),

        "screen_status": "evaluated",
        "note": (
            "All filename groups are evaluated; no cognate/cross-target "
            "classification is applied."
        ),
    }


def screen_file(path: Path, args) -> dict:
    meta = parse_filename(path)

    st = gemmi.read_structure(str(path))

    if len(st) == 0:
        raise ValueError("No structural model found.")

    model = st[0]

    dna = find_chain(model, args.chain_dna)
    rna = find_chain(model, args.chain_rna)
    metal_chain = find_chain(model, args.chain_metal)

    if dna is None:
        raise ValueError(
            f"DNA chain {args.chain_dna!r} not found."
        )

    if rna is None:
        raise ValueError(
            f"RNA chain {args.chain_rna!r} not found."
        )

    dna_residues = iter_nucleic_residues(dna)
    rna_residues = iter_nucleic_residues(rna)

    dna_seq = chain_sequence(dna_residues)
    rna_seq = chain_sequence(rna_residues)

    if "X" in rna_seq:
        raise ValueError(
            f"Unrecognized nucleotide residue in chain B: {rna_seq}"
        )

    target_from_sequence = infer_target_from_sequence(rna_seq)

    if meta.target_from_name != target_from_sequence:
        raise ValueError(
            "Filename/chain-B target mismatch: "
            f"filename says {meta.target_from_name}, "
            f"but chain B matches {target_from_sequence}."
        )

    site_spec = get_site_spec(
        target_from_sequence=target_from_sequence,
        site_label=meta.site_label,
    )

    g = evaluate_geometry(
        dna_chain=dna,
        rna_chain=rna,
        metal_chain=metal_chain,
        rna_residues=rna_residues,
        site_spec=site_spec,
        args=args,
    )

    return make_row(
        path=path,
        meta=meta,
        dna_seq=dna_seq,
        rna_seq=rna_seq,
        target_from_sequence=target_from_sequence,
        site_spec=site_spec,
        g=g,
    )


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def percentage(n, d):
    if d == 0:
        return "NA"
    return f"{100.0*n/d:.2f}%"


def print_summary(rows: list[dict]):
    n_total = len(rows)

    no_cation = [
        r for r in rows
        if r["condition_class"] == "no_explicit_cation"
    ]
    with_cation = [
        r for r in rows
        if r["condition_class"] == "explicit_divalent_cation"
    ]

    permissive = [
        r for r in rows
        if r["geometry_permissive"] == 1
    ]
    strict = [
        r for r in rows
        if r["geometry_strict"] == 1
    ]
    nearest_g = [
        r for r in rows
        if r["nearest_DNA_G_N1_le_4A"] == 1
    ]

    metal_near_p = [
        r for r in with_cation
        if r["metal_P_le_6A"] == 1
    ]
    metal_direct_op = [
        r for r in with_cation
        if r["metal_scissile_OP_le_3A"] == 1
    ]

    missing_metal = [
        r for r in with_cation
        if r["metal_status"] == "expected_metal_missing"
    ]

    print("\n=== SUMMARY ===")
    print(f"Total models evaluated                : {n_total}")
    print(f"Without explicitly specified cation   : {len(no_cation)}")
    print(f"With explicitly specified M2+         : {len(with_cation)}")

    print(
        f"Permissive cleavage geometry          : "
        f"{len(permissive)}/{n_total} "
        f"({percentage(len(permissive), n_total)})"
    )
    print(
        f"Strict cleavage geometry              : "
        f"{len(strict)}/{n_total} "
        f"({percentage(len(strict), n_total)})"
    )
    print(
        f"Nearest DNA G:N1 <= 4 A               : "
        f"{len(nearest_g)}/{n_total} "
        f"({percentage(len(nearest_g), n_total)})"
    )

    print(
        f"Metal <= 6 A from scissile P          : "
        f"{len(metal_near_p)}/{len(with_cation)} "
        f"({percentage(len(metal_near_p), len(with_cation))})"
    )
    print(
        f"Metal <= 3 A from scissile OP1/OP2    : "
        f"{len(metal_direct_op)}/{len(with_cation)} "
        f"({percentage(len(metal_direct_op), len(with_cation))})"
    )

    if missing_metal:
        print(
            f"WARNING: cation-containing filenames with no metal found: "
            f"{len(missing_metal)}"
        )

    print(
        "\nNOTE: all filename groups are evaluated. "
        "No models are skipped on the basis of t1/t2/target_1/target_2 labels."
    )

    print(
        "NOTE: nearest-DNA-G descriptors are exploratory and are not "
        "assignments of canonical 8-17 G13/G6."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Screen all AF3 DNAzyme–RNA models using target/site-defined "
            "local cleavage geometry. No cognate/cross-target filtering."
        )
    )

    ap.add_argument(
        "input",
        help=(
            "mmCIF file or directory; directories are searched recursively"
        ),
    )

    ap.add_argument(
        "-o",
        "--output",
        default="screen_dnazyme_all_v4_results.csv",
        help="Output CSV",
    )

    ap.add_argument("--chain-dna", default="A")
    ap.add_argument("--chain-rna", default="B")
    ap.add_argument("--chain-metal", default="C")

    ap.add_argument(
        "--permissive-o2p-max",
        type=float,
        default=PERMISSIVE_O2P_MAX,
    )
    ap.add_argument(
        "--permissive-angle-min",
        type=float,
        default=PERMISSIVE_ANGLE_MIN,
    )
    ap.add_argument(
        "--strict-o2p-max",
        type=float,
        default=STRICT_O2P_MAX,
    )
    ap.add_argument(
        "--strict-angle-min",
        type=float,
        default=STRICT_ANGLE_MIN,
    )

    ap.add_argument(
        "--nearest-g-n1-max",
        type=float,
        default=EXPLORATORY_NEAREST_G_N1_MAX,
        help=(
            "Exploratory nearest DNA G:N1-to-RNA O2' cutoff; "
            "does not assign canonical G13."
        ),
    )

    ap.add_argument(
        "--metal-p-max",
        type=float,
        default=METAL_NEAR_P_MAX,
        help="Exploratory cutoff for metal proximity to scissile P.",
    )

    ap.add_argument(
        "--metal-direct-o-max",
        type=float,
        default=METAL_DIRECT_O_MAX,
        help=(
            "Exploratory cutoff for metal proximity to scissile OP1/OP2."
        ),
    )

    args = ap.parse_args()

    inp = Path(args.input)

    if inp.is_file():
        files = [inp]

    elif inp.is_dir():
        files = sorted(
            list(inp.rglob("*.cif"))
            + list(inp.rglob("*.mmcif"))
        )

    else:
        sys.exit(f"Input not found: {inp}")

    if not files:
        sys.exit("No .cif or .mmcif files found.")

    rows = []
    errors = []

    for path in files:
        try:
            row = screen_file(path, args)
            rows.append(row)

            print(
                f"OK  {path.name}: "
                f"{row['target_from_sequence']} "
                f"{row['site_label']} "
                f"{row['cleavage_site']}  "
                f"O2-P={row['O2_P_A']} A  "
                f"angle={row['O2_P_O5_deg']} deg  "
                f"perm={row['geometry_permissive']}  "
                f"strict={row['geometry_strict']}"
            )

        except Exception as exc:
            errors.append((path.name, str(exc)))

            print(
                f"ERROR {path.name}: {exc}",
                file=sys.stderr,
            )

    if not rows:
        sys.exit("No valid rows generated.")

    fieldnames = list(rows[0].keys())

    with open(
        args.output,
        "w",
        newline="",
        encoding="utf-8",
    ) as fh:

        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows)
    print(f"\nSaved CSV: {args.output}")

    if errors:
        error_file = Path(args.output).with_suffix(".errors.txt")

        with open(
            error_file,
            "w",
            encoding="utf-8",
        ) as fh:

            for name, message in errors:
                fh.write(f"{name}\t{message}\n")

        print(
            f"Files with errors: {len(errors)} "
            f"(details: {error_file})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

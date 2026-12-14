# -*- coding: utf-8 -*-
"""
General pharmacophore -> PyMOL session builder (command-line driven).

Parses a DataWarrior / LIGAND_SCOUT pharmacophore XML and rebuilds every
feature type as PyMOL CGO geometry over an apo receptor + bound ligand.

USAGE
-----
  1) Explicit paths (works from any directory):
       "C:/Users/gkxiao/AppData/Local/pymol/python.exe" \
         ph4_session_build.py <receptor.pdb> <ligand.sdf> <ph4.pml> [out.pse]
     The 4th argument is optional; default is <pml-stem>_session.pse next to
     the PML. Example for this system:
       python.exe ph4_session_build.py 3n7s_prot.pdb 3n7s_ligand.sdf \
                                       3n7s_intact.pml 3n7s_intact_session.pse

  2) No arguments: files are auto-discovered in the script's own folder
     (*prot*.pdb / *lig*.sdf / *.pml), output <pml-stem>_session.pse.

  3) Inside PyMOL:  run ph4_session_build.py <pdb> <sdf> <pml> [out.pse]

  4) From Python:   m.build_session(pdb, sdf, pml, out)

SUPPORTED FEATURES
------------------
  HBA vector  : target = ligand acceptor, origin = protein donor.
                pointsToLigand="true"  -> ligand sits at the target end.
  HBD vector  : origin = ligand donor, target = protein acceptor.
                pointsToLigand="false" -> ligand sits at the origin end.
  XBD vector  : halogen bond. origin = ligand halogen (sigma-hole),
                target = protein electron donor (O/N).
                pointsToLigand="false".
  * For ALL vectors the chemical arrow direction is origin -> target,
    with the cone stopping just short of the target sphere.
  AR plane    : ring centroid + unit normal; arrows on BOTH faces.
  H / PI / NI : hydrophobic / positive / negative centre (point).
  volume(type="exclusion") : steric exclusion sphere, faint grey, own group.

COLOUR SCHEME
-------------
  HBA, HBD : green donor tail + red body + red head (green/red spheres at ends)
  XBD      : teal (distinct from hydrogen bonds)  <-- easily changed in COL
  AR       : blue disc + blue bidirectional normal arrows
  H        : gold        PI : magenta        NI : blue
  exclusion: faint grey
Feature spheres are semi-transparent balls with a thin wire-frame cage.
"""
import glob
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

from pymol import cmd
from pymol.cgo import (
    ALPHA, BEGIN, COLOR, CONE, CYLINDER, END, SPHERE, TRIANGLES, VERTEX,
)

# --------------------------------------------------------------------------
# configurable behaviour
# --------------------------------------------------------------------------
SHOW_CONTEXT   = True    # sticks for protein/water residues at vector partners
SHOW_LABELS    = True    # label non-exclusion features
SHOW_EXCLUSION = True    # render steric exclusion volumes (faint, own group)

SPHERE_ALPHA  = 0.20
MESH_ALPHA    = 0.85
MESH_SEGMENTS = 28
MESH_THICK    = 0.020

COL = {
    # hydrogen-bond vectors (HBA + HBD): green donor -> red acceptor
    "HB_tail":      (0.10, 0.78, 0.28),   # green tail (donor end)
    "HB_body":      (0.95, 0.12, 0.12),   # red body
    "HB_head":      (0.95, 0.12, 0.12),   # red cone
    "HB_don":       (0.10, 0.78, 0.28),   # donor-end sphere
    "HB_acc":       (0.95, 0.12, 0.12),   # acceptor-end sphere
    "HB_don_shell": (0.70, 1.00, 0.72),
    "HB_acc_shell": (1.00, 0.72, 0.72),
    # halogen bond (XBD) - teal, distinct from H-bonds
    "XBD":          (0.00, 0.72, 0.78),
    "XBD_shell":    (0.62, 0.92, 0.95),
    # aromatic
    "AR":           (0.10, 0.38, 0.95),
    "AR_shell":     (0.55, 0.74, 1.00),
    # hydrophobic
    "H":            (1.00, 0.74, 0.10),
    "H_shell":      (1.00, 0.86, 0.45),
    # charge centres
    "PI":           (0.86, 0.10, 0.55),
    "PI_shell":     (0.98, 0.62, 0.82),
    "NI":           (0.10, 0.60, 1.00),
    "NI_shell":     (0.62, 0.84, 1.00),
    # steric exclusion
    "EXCLUSION":    (0.55, 0.55, 0.58),
}

POS_NAMES = {"PI", "PC", "P", "POS", "POSITIVE", "POSITIVE_IONIZABLE"}
NEG_NAMES = {"NI", "NC", "N", "NEG", "NEGATIVE", "NEGATIVE_IONIZABLE"}
VECTOR_TYPES = {"HBA", "HBD", "XBD"}


# --------------------------------------------------------------------------
# command-line path handling
# --------------------------------------------------------------------------
def _find_one(base, patterns, ext):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(base, pat)))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return hits[0]
    return None


def default_paths(base):
    pdb = _find_one(base, ("*prot*.pdb", "*receptor*.pdb", "*.pdb"), ".pdb")
    sdf = _find_one(base, ("*lig*.sdf", "*.sdf"), ".sdf")
    pml = _find_one(base, ("*ph4*.pml", "*pharmacophore*.pml", "*.pml"), ".pml")
    out = None
    if pml:
        out = os.path.join(base,
                           os.path.splitext(os.path.basename(pml))[0] + "_session.pse")
    return pdb, sdf, pml, out


def resolve_paths(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = [a for a in argv if not a.startswith("-")]
    if len(args) >= 3 and os.path.isfile(args[0]):
        pdb, sdf, pml = args[0], args[1], args[2]
        out = args[3] if len(args) >= 4 and args[3] else \
            os.path.join(os.path.dirname(os.path.abspath(pml)),
                         os.path.splitext(os.path.basename(pml))[0] + "_session.pse")
        return pdb, sdf, pml, out
    if args:
        print("WARNING: expected 3 or 4 path arguments, got %d - "
              "auto-discovering files." % len(args))
    return default_paths(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# pharmacophore XML parsing
# --------------------------------------------------------------------------
def _canon_type(elem):
    raw = elem.get("name") or elem.get("type") or ""
    up = raw.upper()
    if up in VECTOR_TYPES:
        return up
    if up == "AR":
        return "AR"
    if up in POS_NAMES:
        return "PI"
    if up in NEG_NAMES:
        return "NI"
    if up == "H":
        return "H"
    if up == "EXCLUSION":
        return "EXCLUSION"
    return up or "UNKNOWN"


def parse_features(path):
    root = ET.parse(path).getroot()
    feats = []
    for elem in root.iter():
        if elem.tag not in ("vector", "plane", "point", "volume"):
            continue
        pts = {}
        for child in elem:
            if child.tag not in ("target", "origin", "position", "normal"):
                continue
            pts[child.tag] = (float(child.get("x3")),
                              float(child.get("y3")),
                              float(child.get("z3")))
            tol = child.get("tolerance")
            if tol is not None:
                pts[child.tag + "_tol"] = float(tol)
        feats.append({
            "id": int(elem.get("featureId")),
            "type": _canon_type(elem),
            "raw_type": elem.get("name") or elem.get("type") or "",
            "geom": elem.tag,
            "pointsToLigand": elem.get("pointsToLigand", "false") == "true",
            "envCompound": elem.get("envCompound", ""),
            **pts,
        })
    feats.sort(key=lambda f: f["id"])
    return feats


# --------------------------------------------------------------------------
# vector helpers
# --------------------------------------------------------------------------
def add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def length(a): return math.sqrt(dot(a, a))

def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])

def unit(a):
    L = length(a)
    return mul(a, 1.0 / L) if L > 1e-12 else (0.0, 0.0, 1.0)


# --------------------------------------------------------------------------
# CGO primitives
# --------------------------------------------------------------------------
def _a(v): return [ALPHA, float(v)]
def _c(col): return [COLOR, float(col[0]), float(col[1]), float(col[2])]

def sphere(p, r, col, alpha=1.0):
    return (_a(alpha) + _c(col) +
            [SPHERE, p[0], p[1], p[2], float(r)] + _a(1.0))

def cylinder(p1, p2, r, col, alpha=1.0):
    return (_a(alpha) + _c(col) +
            [CYLINDER, p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], float(r)] +
            [col[0], col[1], col[2], col[0], col[1], col[2]] + _a(1.0))

def cone(p1, p2, r1, r2, col, alpha=1.0):
    return (_a(alpha) + _c(col) +
            [CONE, p1[0], p1[1], p1[2], p2[0], p2[1], p2[2],
             float(r1), float(r2)] +
            [col[0], col[1], col[2], col[0], col[1], col[2], 1.0, 1.0] +
            _a(1.0))

def arrow(p1, p2, col, r=0.09, head_len=0.55, head_r=0.26):
    d = sub(p2, p1)
    L = length(d)
    if L < 1e-6:
        return []
    u = unit(d)
    hl = min(head_len, 0.45 * L)
    shaft_end = sub(p2, mul(u, hl))
    return cylinder(p1, shaft_end, r, col) + cone(shaft_end, p2, head_r, 0.0, col)

def vector_arrow(p1, p2, tail_col, body_col, head_col,
                 r=0.09, tail_len=1.00, head_len=0.55, head_r=0.26):
    """Three-colour vector: coloured tail -> body -> head at p2."""
    d = sub(p2, p1)
    L = length(d)
    if L < 1e-6:
        return []
    u = unit(d)
    hl = min(head_len, 0.36 * L)
    tl = min(tail_len, 0.33 * L)
    tail_end = add(p1, mul(u, tl))
    shaft_end = sub(p2, mul(u, hl))
    if dot(sub(shaft_end, tail_end), u) <= 0:
        shaft_end = tail_end
    out = cylinder(p1, tail_end, r * 1.45, tail_col)
    if length(sub(shaft_end, tail_end)) > 1e-3:
        out += cylinder(tail_end, shaft_end, r, body_col)
    out += cone(shaft_end, p2, head_r, 0.0, head_col)
    return out

def plane_basis(n):
    u = unit(n)
    ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (0.0, 1.0, 0.0)
    v = unit(cross(ref, u))
    return v, cross(u, v)

def ring(p, n, radius, col, thick=0.045, nseg=40, alpha=1.0):
    v, w = plane_basis(n)
    pts = [add(p, add(mul(v, radius * math.cos(2 * math.pi * i / nseg)),
                      mul(w, radius * math.sin(2 * math.pi * i / nseg))))
           for i in range(nseg)]
    out = []
    for i in range(nseg):
        out += cylinder(pts[i], pts[(i + 1) % nseg], thick, col, alpha)
    return out

def disc(p, n, radius, col, alpha=0.30, nseg=40):
    v, w = plane_basis(n)
    pts = [add(p, add(mul(v, radius * math.cos(2 * math.pi * i / nseg)),
                      mul(w, radius * math.sin(2 * math.pi * i / nseg))))
           for i in range(nseg)]
    out = _a(alpha) + _c(col) + [BEGIN, TRIANGLES]
    for i in range(nseg):
        out += ([VERTEX, p[0], p[1], p[2]] +
                [VERTEX, pts[i][0], pts[i][1], pts[i][2]] +
                [VERTEX, pts[(i + 1) % nseg][0],
                         pts[(i + 1) % nseg][1],
                         pts[(i + 1) % nseg][2]])
    return out + [END] + _a(1.0)

def mesh_sphere(p, r, col, alpha=SPHERE_ALPHA, nseg=MESH_SEGMENTS,
                thick=MESH_THICK):
    out = sphere(p, r, col, alpha=alpha)
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        v, w = plane_basis(axis)
        pts = [add(p, add(mul(v, r * math.cos(2 * math.pi * i / nseg)),
                          mul(w, r * math.sin(2 * math.pi * i / nseg))))
               for i in range(nseg)]
        for i in range(nseg):
            out += cylinder(pts[i], pts[(i + 1) % nseg], thick, col,
                            alpha=MESH_ALPHA)
    return out


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def build_geometry(feats):
    keys = ("HBA", "HBD", "XBD", "AR", "H", "PI", "NI", "EXCLUSION")
    core = {k: [] for k in keys}
    shells = {k: [] for k in keys}
    labels = []
    unknown = []

    for f in feats:
        t = f["type"]

        if t in VECTOR_TYPES:
            if "origin" not in f or "target" not in f:
                continue
            org, tgt = f["origin"], f["target"]
            u = unit(sub(tgt, org))
            tip = sub(tgt, mul(u, 0.70))   # keep the cone outside the end sphere

            if t == "XBD":
                tail = body = head = COL["XBD"]
                don = acc = COL["XBD"]
                dshell = ashell = COL["XBD_shell"]
            else:                              # HBA and HBD share H-bond colours
                tail, body, head = COL["HB_tail"], COL["HB_body"], COL["HB_head"]
                don, acc = COL["HB_don"], COL["HB_acc"]
                dshell, ashell = COL["HB_don_shell"], COL["HB_acc_shell"]

            core[t] += mesh_sphere(org, 0.30, don)   # donor end
            core[t] += mesh_sphere(tgt, 0.55, acc)   # acceptor end
            core[t] += vector_arrow(org, tip, tail, body, head)
            shells[t] += sphere(org, f["origin_tol"], dshell, alpha=0.04)
            shells[t] += sphere(tgt, f["target_tol"], ashell, alpha=0.05)
            labels.append((f["id"], t, tgt))

        elif t == "AR":
            p, n = f["position"], f["normal"]
            core[t] += disc(p, n, 1.40, COL["AR"], alpha=0.30)
            core[t] += ring(p, n, 1.40, COL["AR"], thick=0.05)
            for sgn in (1.0, -1.0):
                core[t] += arrow(p, add(p, mul(n, 2.70 * sgn)), COL["AR"],
                                 r=0.085, head_len=0.62, head_r=0.28)
            shells[t] += sphere(p, f["position_tol"], COL["AR_shell"], alpha=0.055)
            half = math.tan(f["normal_tol"])
            for sgn in (1.0, -1.0):
                shells[t] += cone(p, add(p, mul(n, 1.80 * sgn)),
                                  1.80 * half, 0.0, COL["AR_shell"], alpha=0.05)
            labels.append((f["id"], t, p))

        elif t == "EXCLUSION":
            p = f["position"]
            core[t] += sphere(p, f["position_tol"], COL["EXCLUSION"], alpha=0.12)

        elif t in ("H", "PI", "NI") and "position" in f:
            p = f["position"]
            core[t] += mesh_sphere(p, 0.85, COL[t])
            shells[t] += sphere(p, f["position_tol"], COL[t + "_shell"], alpha=0.06)
            labels.append((f["id"], t, p))

        else:
            unknown.append((f["id"], f["raw_type"]))

    if unknown:
        print("WARNING: unhandled features: %s" %
              ", ".join("%d(%s)" % u for u in unknown))
    return core, shells, labels


# --------------------------------------------------------------------------
# interaction-partner residues (auto-detected, no hard-coded numbers)
# --------------------------------------------------------------------------
def detect_context_residues(feats, cutoff=3.5):
    """Protein/water residues at the receptor side of every vector feature.

    HBA receptor end = origin; HBD / XBD receptor end = target.
    """
    points = []
    for f in feats:
        if f["type"] == "HBA" and "origin" in f:
            points.append(f["origin"])
        elif f["type"] in ("HBD", "XBD") and "target" in f:
            points.append(f["target"])
    if not points:
        return []

    model = cmd.get_model("receptor and (name N or name O)", 1)
    polar = [(a.chain, a.resi, a.coord[0], a.coord[1], a.coord[2])
             for a in model.atom]

    found = []
    for p in points:
        best, best_d = None, cutoff
        for ch, ri, x, y, z in polar:
            d = math.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2)
            if d < best_d:
                best, best_d = (ch, ri), d
        if best is not None and best not in found:
            found.append(best)
    return found


def residue_selection(residues):
    parts = []
    for ch, ri in residues:
        tokens = (["chain %s" % ch] if ch else []) + ["resi %s" % ri]
        parts.append("(" + " and ".join(tokens) + ")")
    return " or ".join(parts)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
LAYERS = (("HBA", "HBA"), ("HBD", "HBD"), ("XBD", "XBD"),
          ("AR", "Aromatic"), ("H", "Hydrophobic"),
          ("PI", "Positive"), ("NI", "Negative"),
          ("EXCLUSION", "Exclusion"))


def build_session(pdb=None, sdf=None, pml=None, out=None):
    pdb = pdb or PDB
    sdf = sdf or SDF
    pml = pml or PML
    out = out or (os.path.splitext(pml)[0] + "_session.pse")

    for path in (pdb, sdf, pml):
        if not os.path.isfile(path):
            raise IOError("missing input file: %s" % path)

    feats = parse_features(pml)
    core, shells, labels = build_geometry(feats)

    cmd.delete("all")
    cmd.load(pdb, "receptor")
    cmd.load(sdf, "ligand")
    cmd.hide("everything")

    cmd.create("receptor_cartoon", "receptor and name CA")
    cmd.show("cartoon", "receptor_cartoon")
    cmd.color("gray80", "receptor_cartoon")
    cmd.set("cartoon_transparency", 0.0)
    cmd.hide("everything", "receptor")

    cmd.show("sticks", "ligand")
    cmd.util.cbag("ligand")
    cmd.set("stick_radius", 0.16)

    context_res = detect_context_residues(feats)
    if SHOW_CONTEXT and context_res:
        cmd.create("PH4_context", residue_selection(context_res))
        cmd.show("sticks", "PH4_context")
        cmd.util.cbag("PH4_context")
        print("Interaction partners (auto-detected): %s" %
              ", ".join("%s%s" % (c + " " if c else "", r)
                        for c, r in context_res))

    obj_names = []
    for key, label in LAYERS:
        if key == "EXCLUSION" and not SHOW_EXCLUSION:
            continue
        if core[key]:
            cmd.load_cgo(core[key], "PH4_%s" % label)
            obj_names.append("PH4_%s" % label)
        if shells[key]:
            cmd.load_cgo(shells[key], "PH4_%s_tolerance" % label)
            obj_names.append("PH4_%s_tolerance" % label)

    if SHOW_LABELS and labels:
        for fid, typ, p in labels:
            name = "PH4_lbl_%d" % fid
            cmd.pseudoatom(name, pos=[p[0], p[1], p[2]],
                           label="%s %d" % (typ, fid))
            obj_names.append(name)
        cmd.show("labels", "PH4_lbl_*")
        cmd.set("label_size", 10)
        cmd.set("label_color", "black")

    if obj_names:
        cmd.group("pharmacophore", " ".join(obj_names))

    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.center("ligand")
    cmd.zoom("ligand", 13)
    cmd.save(out)

    counts = {}
    for f in feats:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    print("Pharmacophore (%s): %d features -> %s" %
          (os.path.basename(pml), len(feats),
           ", ".join("%s=%d" % kv for kv in sorted(counts.items()))))
    print("CGO objects: %d" % len(obj_names))
    print("Session saved to: %s" % out)
    return feats, obj_names


# defaults used only when build_session() is called with no arguments
BASE = os.path.dirname(os.path.abspath(__file__))
PDB, SDF, PML, OUT = default_paths(BASE)


if __name__ == "__main__":
    p, s, f, o = resolve_paths()
    if not p or not s or not f:
        raise SystemExit("Could not resolve input files: pdb=%s sdf=%s pml=%s" %
                         (p, s, f))
    build_session(p, s, f, o)

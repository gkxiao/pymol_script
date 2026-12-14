# -*- coding: utf-8 -*-
"""
build_ph4_model.py -- build a pharmacophore model INSIDE a running PyMOL.

USAGE  (that's the whole thing):
--------------------------------
    run build_ph4_model.py

Nothing else to type.  The script looks in its OWN directory for:
  * a pharmacophore file   (single *.pml, or one with "ph4"/"pharm" in its name)
  * receptor object named  "prot"
  * ligand   object named  "lig"
and builds the model in the current 3D viewport.  It does not load structure
files and does not save a .pse.

Preparation (do this once, before the run command):
    load 3n7s_prot.pdb,   prot
    load 3n7s_ligand.sdf, lig

If the PML is ambiguous (several *.pml files) or you want other object names,
the registered command accepts explicit arguments (PyMOL splits on COMMAS):
    build_ph4_model 3n7s_intact.pml prot, lig
NOTE: PyMOL command arguments are comma-separated, NOT space-separated.

SUPPORTED FEATURES / COLOURS  (identical to the earlier session)
----------------------------------------------------------------
  HBA/HBD vectors : green donor tail + red body + red cone (origin -> target)
  XBD vector      : teal halogen bond (origin -> target)
  AR plane        : blue disc + blue bidirectional normal arrows
  H / PI / NI     : gold / magenta / blue semi-transparent mesh spheres
  exclusion       : faint grey spheres (own object, toggleable)
"""
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET

from pymol import cmd
from pymol.cgo import (
    ALPHA, BEGIN, COLOR, CONE, CYLINDER, END, SPHERE, TRIANGLES, VERTEX,
)

# --------------------------------------------------------------------------
# configurable behaviour
# --------------------------------------------------------------------------
SHOW_CONTEXT   = True
SHOW_LABELS    = True
SHOW_EXCLUSION = True

SPHERE_ALPHA  = 0.20
MESH_ALPHA    = 0.85
MESH_SEGMENTS = 28
MESH_THICK    = 0.020

COL = {
    "HB_tail":      (0.10, 0.78, 0.28),
    "HB_body":      (0.95, 0.12, 0.12),
    "HB_head":      (0.95, 0.12, 0.12),
    "HB_don":       (0.10, 0.78, 0.28),
    "HB_acc":       (0.95, 0.12, 0.12),
    "HB_don_shell": (0.70, 1.00, 0.72),
    "HB_acc_shell": (1.00, 0.72, 0.72),
    "XBD":          (0.00, 0.72, 0.78),
    "XBD_shell":    (0.62, 0.92, 0.95),
    "AR":           (0.10, 0.38, 0.95),
    "AR_shell":     (0.55, 0.74, 1.00),
    "H":            (1.00, 0.74, 0.10),
    "H_shell":      (1.00, 0.86, 0.45),
    "PI":           (0.86, 0.10, 0.55),
    "PI_shell":     (0.98, 0.62, 0.82),
    "NI":           (0.10, 0.60, 1.00),
    "NI_shell":     (0.62, 0.84, 1.00),
    "EXCLUSION":    (0.55, 0.55, 0.58),
}

POS_NAMES   = {"PI", "PC", "P", "POS", "POSITIVE", "POSITIVE_IONIZABLE"}
NEG_NAMES   = {"NI", "NC", "N", "NEG", "NEGATIVE", "NEGATIVE_IONIZABLE"}
VECTOR_TYPES = {"HBA", "HBD", "XBD"}
LAYERS = (("HBA", "HBA"), ("HBD", "HBD"), ("XBD", "XBD"),
          ("AR", "Aromatic"), ("H", "Hydrophobic"),
          ("PI", "Positive"), ("NI", "Negative"),
          ("EXCLUSION", "Exclusion"))

# object names this script owns (safe to delete on re-run)
CARTOON_OBJ = "ph4_receptor_cartoon"
CONTEXT_OBJ = "PH4_context"
GROUP_OBJ   = "pharmacophore"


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
            tip = sub(tgt, mul(u, 0.70))   # cone stops outside the end sphere

            if t == "XBD":
                tail = body = head = COL["XBD"]
                don = acc = COL["XBD"]
                dshell = ashell = COL["XBD_shell"]
            else:
                tail, body, head = COL["HB_tail"], COL["HB_body"], COL["HB_head"]
                don, acc = COL["HB_don"], COL["HB_acc"]
                dshell, ashell = COL["HB_don_shell"], COL["HB_acc_shell"]

            core[t] += mesh_sphere(org, 0.30, don)
            core[t] += mesh_sphere(tgt, 0.55, acc)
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
# interaction-partner residues (auto-detected)
# --------------------------------------------------------------------------
def detect_context_residues(feats, prot, cutoff=3.5):
    """Polar residues/waters at the receptor side of every vector feature."""
    points = []
    for f in feats:
        if f["type"] == "HBA" and "origin" in f:
            points.append(f["origin"])
        elif f["type"] in ("HBD", "XBD") and "target" in f:
            points.append(f["target"])
    if not points:
        return []

    sel = "%s and (name N or name O)" % prot
    model = cmd.get_model(sel, 1)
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


def residue_selection(residues, prot):
    parts = []
    for ch, ri in residues:
        tokens = (["chain %s" % ch] if ch else []) + ["resi %s" % ri]
        parts.append("(%s and %s)" % (prot, " and ".join(tokens)))
    return " or ".join(parts)


# --------------------------------------------------------------------------
# path resolution for the PML argument
# --------------------------------------------------------------------------
def _script_dir():
    # PyMOL's `run` executes the script in the "pymol" namespace, where
    # __file__ points at PyMOL's own __init__.py -- NOT this script.  The
    # executing frame's filename is the reliable source for the real path.
    try:
        import inspect
        frame_file = inspect.getfile(inspect.currentframe())
        return os.path.dirname(os.path.abspath(frame_file))
    except Exception:
        pass
    # Fallback for direct python.exe execution (where __file__ is correct).
    try:
        if "__init__" not in os.path.basename(__file__):
            return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        pass
    return os.getcwd()

def _resolve_pml(path):
    if path and os.path.isfile(path):
        return os.path.abspath(path)
    cand = os.path.join(_script_dir(), path or "")
    if path and os.path.isfile(cand):
        return cand
    if not path:                       # no argument: auto-discover in script dir
        found = _discover_pml(_script_dir())
        if found:
            return found
    return os.path.abspath(path or "")  # will raise a clear IOError below


def _discover_pml(base):
    """Pick the pharmacophore PML in *base*: prefer ph4/pharm names, else the
    only *.pml present.  Returns None if none/ambiguous."""
    pmls = sorted(glob.glob(os.path.join(base, "*.pml")))
    if not pmls:
        return None
    if len(pmls) == 1:
        return pmls[0]
    preferred = [p for p in pmls
                 if any(k in os.path.basename(p).lower()
                        for k in ("ph4", "pharm"))]
    return preferred[0] if len(preferred) == 1 else None


# --------------------------------------------------------------------------
# main builder -- works on objects ALREADY in the session
# --------------------------------------------------------------------------
def build_ph4(pml=None, prot="prot", lig="lig"):
    pml = _resolve_pml(pml)
    if not pml or not os.path.isfile(pml):
        raise IOError("pharmacophore file not found (looked in %s). "
                      "Pass an explicit path: build_ph4_model <file.pml>"
                      % _script_dir())

    names = cmd.get_names("objects")
    for obj in (prot, lig):
        if obj not in names:
            raise RuntimeError(
                "object '%s' not found in PyMOL -- load it first, e.g. "
                "load xxx.pdb, %s" % (obj, obj))

    feats = parse_features(pml)
    core, shells, labels = build_geometry(feats)

    # clear objects owned by a previous run (never touch prot/lig)
    stale = {CARTOON_OBJ, CONTEXT_OBJ, GROUP_OBJ}
    stale.update(n for n in names if n.startswith("PH4_"))
    existing = set(cmd.get_names())   # all objects + groups (version-safe)
    for nm in stale:
        if nm in existing:
            try:
                cmd.delete(nm)
            except Exception:
                pass

    # receptor: CA-only cartoon gives a solid ribbon (full-atom + CONECT
    # otherwise renders as disconnected beads in PyMOL)
    cmd.create(CARTOON_OBJ, "%s and name CA" % prot)
    cmd.show("cartoon", CARTOON_OBJ)
    cmd.color("gray80", CARTOON_OBJ)
    cmd.set("cartoon_transparency", 0.0)
    cmd.hide("everything", prot)

    # ligand
    cmd.show("sticks", lig)
    try:
        cmd.util.cbag(lig)
    except Exception:
        pass
    cmd.set("stick_radius", 0.16)

    # interaction partners
    context_res = detect_context_residues(feats, prot)
    if SHOW_CONTEXT and context_res:
        cmd.create(CONTEXT_OBJ, residue_selection(context_res, prot))
        cmd.show("sticks", CONTEXT_OBJ)
        try:
            cmd.util.cbag(CONTEXT_OBJ)
        except Exception:
            pass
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
        cmd.group(GROUP_OBJ, " ".join(obj_names))

    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.center(lig)
    cmd.zoom(lig, 13)

    counts = {}
    for f in feats:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    print("Pharmacophore (%s): %d features -> %s" %
          (os.path.basename(pml), len(feats),
           ", ".join("%s=%d" % kv for kv in sorted(counts.items()))))
    print("Built %d pharmacophore objects over '%s' / '%s'." %
          (len(obj_names), prot, lig))
    return feats, obj_names


# --------------------------------------------------------------------------
# command-line front end (registered as a PyMOL command)
# --------------------------------------------------------------------------
def _parse_args(args):
    """Flatten PyMOL args (comma-split) into tokens.

    'build_ph4_moldel 3n7s_intact.pml prot, lig'  -> ['3n7s_intact.pml','prot','lig']
    """
    tokens = []
    for a in args:
        for t in str(a).replace(",", " ").split():
            tokens.append(t)
    return tokens


def build_cmd(*args, **kwargs):
    """Entry point. With NO args, auto-discover the PML next to this script
    and use the default prot/lig objects -- this is the `run` path."""
    tokens = _parse_args(args)
    pml = tokens[0] if tokens else None
    prot = tokens[1] if len(tokens) > 1 else "prot"
    lig = tokens[2] if len(tokens) > 2 else "lig"
    if tokens:
        print("build_ph4_model: explicit pml=%s prot=%s lig=%s" % (pml, prot, lig))
    else:
        print("build_ph4_model: auto-discovering PML in %s, objects prot/lig"
              % _script_dir())
    return build_ph4(pml, prot, lig)


# Register the command so it can be re-run with optional explicit arguments.
# The plain `run build_ph4_model.py` path calls build_cmd() at the bottom too.
cmd.extend("build_ph4_model", build_cmd)
cmd.extend("build_ph4_model.py", build_cmd)

print("build_ph4_model.py ready.")

# PyMOL executes `run` scripts with __name__ == "pymol" (not "__main__").
# Auto-build on run with NO arguments -> discover PML + prot/lig objects.
if __name__ == "pymol":
    build_cmd()
# Direct execution via the bundled python.exe: optional positional args.
elif __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("-")]
    build_cmd(*argv)

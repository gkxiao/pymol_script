# -*- coding: utf-8 -*-
"""
Maestro / Schrodinger-style protein-ligand interaction rendering for PyMOL.
Tested with PyMOL 3.0.

USAGE (in PyMOL GUI, or from a script):
    load your_complex.pdb
    run apply_maestro_style.py
    apply_style protein, ligand

If `ligand` is omitted, the largest non-water HETATM group is auto-detected.
All colors/settings below are the exact values recovered from the reference session.
"""
from pymol import cmd
import math
import os
import re
import xml.etree.ElementTree as ET

# ------------------------- exact palette (from session) ---------------------
PALETTE = {
    'helix':      'yellow',        # rgb(1.00, 1.00, 0.18) -> #FFFF2E
    'sheet':      'grey70',        # grey ribbons
    'loop':       'green',         # rgb(0.00, 0.80, 0.00) -> #00CC00
    'prot_C':     'grey50',        # rgb(0.502,0.502,0.502)
    'lig_C':      'grey90',        # rgb(0.902,0.902,0.902) light grey ligand
    'N':          [0.18, 0.18, 1.00],
    'O':          [1.00, 0.18, 0.18],
    'S':          [1.00, 1.00, 0.42],
    'Br':         [0.549, 0.0, 0.0],
    'hbond':      [1.00, 1.00, 0.00],   # yellow dashed
    'saltbridge': [1.00, 0.18, 1.00],   # magenta dashed
    'bad':        [1.00, 0.533, 0.0],   # orange dashed
    'pipi':       [0.024, 0.773, 1.00], # cyan dashed
    'picat':      [0.275, 0.549, 0.0],  # olive dashed
    'hydrophobic':[0.20, 0.65, 0.35],   # green dashed (CDPKit H features)
    'halogen':    [0.55, 0.35, 0.85],   # purple dashed (CDPKit XBD features)
    'label':      'grey80',
}

# CDPKit LIGAND_SCOUT pharmacophore feature name -> palette key.
# Feature types come straight from the PML XML <point/plane/vector name="...">.
CDPKIT_FEATURE_COLOR = {
    'HBD': 'hbond',        # H-bond donor      -> yellow dashed
    'HBA': 'hbond',        # H-bond acceptor   -> yellow dashed
    'D':   'hbond',        # donor (alias)
    'A':   'hbond',        # acceptor (alias)
    'NI':  'saltbridge',   # negative ionizable -> magenta dashed
    'PI':  'saltbridge',   # positive ionizable -> magenta dashed
    'AR':  'pipi',         # aromatic          -> cyan dashed
    'H':   'hydrophobic',  # hydrophobic       -> green dashed
    'XBD': 'halogen',      # halogen bond donor -> purple dashed
}

GLOBALS = {
    'stick_radius': 0.16,
    'cartoon_helix_radius': 2.25,
    'cartoon_loop_radius': 0.125,
    'cartoon_rect_length': 0.805,
    'cartoon_rect_width': 0.15,
    'cartoon_oval_length': 0.805,
    'cartoon_oval_width': 0.15,
    'cartoon_fancy_helices': 0,
    'cartoon_side_chain_helper': 0,
    'dash_length': 0.15,
    'dash_gap': 0.45,
    'label_size': 14.0,
    'label_font_id': 5,
    'two_sided_lighting': 1,
    'antialias': 1,
}

# register custom colors once
for _k, _v in PALETTE.items():
    if isinstance(_v, list):
        try: cmd.set_color('ms_' + _k, _v)
        except Exception: pass


def _cname(key):
    """Return a PyMOL color name for a palette key."""
    v = PALETTE[key]
    return 'ms_' + key if isinstance(v, list) else v


def _set_globals():
    for k, v in GLOBALS.items():
        try: cmd.set(k, v)
        except Exception: pass


def color_complex(*sels):
    """Schrodinger element palette: grey protein C, light-grey ligand C.

    Implemented explicitly instead of util.cba so it works with any atom naming.
    """
    for sel in sels:
        if not sel: continue
        cmd.color(PALETTE['prot_C'], sel + ' and element C')
        cmd.color(PALETTE['lig_C'], sel + ' and element C and not polymer')
        for el in ('N', 'O', 'S', 'Br', 'H'):
            if el in PALETTE:
                try: cmd.color(_cname(el), sel + ' and element ' + el)
                except Exception: pass


def hide_nonpolar_h(*sels):
    """Hide non-polar hydrogens (H bonded to carbon) in the given selections.

    Polar hydrogens (H bonded to N/O/S, e.g. amide NH, hydroxyl OH) are kept
    visible.  Uses the covalent-bond distance criterion '<= 1.2 A', which was
    cross-checked against an explicit nearest-heavy-atom bond calculation
    (3n7s: protein 1570 C-H / 673 polar H; ligand 41 / 7 -- identical counts).
    This build of PyMOL has no 'polar_hydrogens' selector and its 'bonded'
    selector misbehaves, hence the distance-based selector.

    Call this LAST among styling steps, because cmd.show('sticks', ...) can
    re-show hydrogens that were previously hidden.
    """
    parts = [s for s in sels if s and s != 'none']
    if not parts:
        return 0
    sel = '(' + ' or '.join('(%s)' % s for s in parts) + ')'
    hsel = sel + ' and element H within 1.2 of element C'
    try:
        n = len(cmd.get_model(hsel).atom)
    except Exception:
        n = 0
    if n:
        cmd.hide('everything', hsel)
    return n


def style_cartoon(prot):
    """Cartoon colored by secondary structure: yellow helix / grey sheet / green loop."""
    cmd.dss(prot)
    cmd.set('cartoon_color', -1)
    cmd.set('cartoon_color', PALETTE['helix'], prot + ' and ss h')
    cmd.set('cartoon_color', PALETTE['sheet'], prot + ' and ss s')
    cmd.set('cartoon_color', PALETTE['loop'], prot + ' and ss l')
    cmd.show('cartoon', prot)
    cmd.hide('lines', prot)


def show_contact_sidechains(prot, lig, cutoff=5.0):
    """Thin lines for protein side chains around the ligand (as in reference)."""
    near = '(%s around %g) and sidechain and polymer' % (prot, cutoff)
    cmd.show('lines', near)
    cmd.hide('lines', near + ' and backbone')


def _atoms(selection):
    m = cmd.get_model(selection)
    return [(a.index, a.resn, str(a.resi), a.chain, a.name,
             getattr(a, 'symbol', '') or getattr(a, 'element', ''), a.coord)
            for a in m.atom]


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def draw_hbonds(prot, lig, tag='ms_hbond', cutoff=3.35):
    """Protein<->ligand polar contacts -> yellow dashed lines.

    One dashed line per ligand polar atom (to nearest protein polar atom),
    mirroring how a single H-bond is drawn per donor/acceptor in the reference.
    """
    pa = _atoms('(%s around %g) and (element N or element O)' % (lig, cutoff))
    la = _atoms(lig + ' and (element N or element O)')
    n = 0
    for b in la:
        best = None
        for a in pa:
            d = _dist(a[6], b[6])
            if d <= cutoff and (best is None or d < best[0]):
                best = (d, a)
        if best:
            a = best[1]
            n += 1
            nm = '%s_%02d' % (tag, n)
            try:
                cmd.distance(nm, 'index %d' % a[0], 'index %d' % b[0])
                cmd.color(_cname('hbond'), nm)
                cmd.hide('labels', nm)   # hide the numeric distance label
            except Exception: pass
    try: cmd.group(tag + 's', '%s_*' % tag)
    except Exception: pass
    return n


def draw_saltbridges(prot, lig, tag='ms_salt', cutoff=4.0):
    """Cross-complex carboxylate O <-> basic N -> magenta dashed lines."""
    acid_p = _atoms('(%s around %g) and (name OD1 or name OD2 or name OE1 or name OE2)' % (lig, cutoff))
    base_p = _atoms('(%s around %g) and (name NZ or name NH1 or name NH2 or name ND1 or name NE2)' % (lig, cutoff))
    acid_l = _atoms(lig + ' and (name OD1 or name OD2 or name OE1 or name OE2)')
    base_l = _atoms(lig + ' and (name NZ or name NH1 or name NH2 or name ND1 or name NE2)')
    n = 0
    for acids, bases in ((acid_l, base_p), (acid_p, base_l)):
        for a in acids:
            best = None
            for b in bases:
                d = _dist(a[6], b[6])
                if d <= cutoff and (best is None or d < best[0]):
                    best = (d, b)
            if best:
                b = best[1]
                n += 1
                nm = '%s_%02d' % (tag, n)
                try:
                    cmd.distance(nm, 'index %d' % a[0], 'index %d' % b[0])
                    cmd.color(_cname('saltbridge'), nm)
                    cmd.hide('labels', nm)
                except Exception: pass
    try: cmd.group(tag + 's', '%s_*' % tag)
    except Exception: pass
    return n


def label_contact_residues(prot, lig, cutoff=4.5):
    """'RESN RESI' labels on CAs near the ligand, as in the reference image."""
    sel = '(%s around %g) and name CA and polymer' % (prot, cutoff)
    cmd.label(sel, 'resn + " " + resi')
    cmd.set('label_color', PALETTE['label'])


def autodetect_ligand():
    """Detect the ligand, returned as a PyMOL selection string.

    Strategy 1: a whole object that is mostly HETATM (typical for an SDF/SDF
                loaded ligand, whose resn/resi may be empty).
    Strategy 2: largest non-water HETATM residue group (PDB complex).
    """
    # Strategy 1: object-level detection (handles standalone SDF ligands)
    for name in cmd.get_names('objects'):
        try:
            atoms = cmd.get_model(name).atom
        except Exception:
            continue
        if not atoms:
            continue
        het = sum(1 for a in atoms if getattr(a, 'hetatm', 0))
        if het and het / float(len(atoms)) > 0.8:
            return name
    # Strategy 2: residue-group detection (handles PDB complexes)
    m = cmd.get_model('hetatm and not solvent')
    groups = {}
    for a in m.atom:
        groups.setdefault((a.resn, str(a.resi), a.chain), []).append(a)
    if not groups:
        return None
    key = max(groups, key=lambda k: len(groups[k]))
    return 'resn %s and resi %s and chain %s' % key


def autodetect_protein():
    """Largest polymer object, returned as an object-name selection string."""
    best, best_n = None, 0
    for name in cmd.get_names('objects'):
        try:
            atoms = cmd.get_model(name).atom
        except Exception:
            continue
        n = sum(1 for a in atoms if getattr(a, 'hetatm', 0) == 0)
        if n > best_n:
            best, best_n = name, n
    return best


def apply_style(protein=None, ligand='', bg='black',
                hbonds=False, saltbridges=False, labels=True, sidechains=True,
                hide_nonpolar=True):
    """One-call style application.

    protein   : selection name for the protein
    ligand    : selection name for the ligand ('' -> auto-detect)
    bg        : 'black' or 'white'
    hbonds / saltbridges / labels / sidechains : toggle each decoration
    hide_nonpolar : hide C-H hydrogens on protein & ligand (keep polar H)

    NOTE: hbonds/saltbridges are OFF by default. The geometric approximation
    mis-assigns interaction partners; they will be rebuilt from an explicit
    interaction table. Pass hbonds=True, saltbridges=True only if you accept
    the approximate, purely distance-based assignment.
    """
    if not protein:
        protein = autodetect_protein() or 'protein'
    if not ligand:
        ligand = autodetect_ligand()
    if not ligand:
        print('WARN: no ligand detected; styling protein only')
        ligand = 'none'

    _set_globals()
    cmd.bg_color(bg)
    color_complex(protein, None if ligand == 'none' else ligand)
    style_cartoon(protein)

    if ligand != 'none':
        cmd.show('sticks', ligand)
        cmd.hide('cartoon', ligand)
        if sidechains: show_contact_sidechains(protein, ligand)
        if hbonds: draw_hbonds(protein, ligand)
        if saltbridges: draw_saltbridges(protein, ligand)
        if labels: label_contact_residues(protein, ligand)
        try: cmd.show('sticks', '(%s around 4) and solvent' % ligand)
        except Exception: pass

        # Hide non-polar (C-H) hydrogens on both partners. Must run after all
        # show('sticks'/'lines') calls, which can re-reveal hidden hydrogens.
        if hide_nonpolar:
            hide_nonpolar_h(protein, ligand)

        cmd.zoom('(%s around 6) or %s' % (protein, ligand), 2)

        # Hide numeric distance labels last (doing this mid-style can reset
        # per-atom cartoon colors in PyMOL 3).
        for nm in cmd.get_names('objects'):
            if nm.startswith('ms_hbond_') or nm.startswith('ms_salt_'):
                try: cmd.set('label_size', 0, nm)
                except Exception: pass

    print('Applied Maestro-style | protein=%s | ligand=%s' % (protein, ligand))


# ---------------------------------------------------------------------------
# CDPKit LIGAND_SCOUT interactions (feature-true, no geometric guessing)
# ---------------------------------------------------------------------------
def _nearest_heavy(coord, atoms):
    """Return (distance, atom) for the closest non-H atom to coord."""
    best = None
    for a in atoms:
        if getattr(a, 'symbol', '') == 'H':
            continue
        d = math.sqrt(sum((a.coord[k] - coord[k]) ** 2 for k in range(3)))
        if best is None or d < best[0]:
            best = (d, a)
    return best


def _parse_residue_token(tok):
    """'TRP_84_D' / 'HOH_202_A' -> (resn, resi, chain) or None."""
    m = re.match(r'^([A-Za-z]+)_(-?\d+)_([A-Za-z0-9]+)$', tok.strip())
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def _pocket_atoms(tok):
    """Atoms of a CDPKit envCompound residue token in the loaded protein."""
    parsed = _parse_residue_token(tok)
    if not parsed:
        return []
    resn, resi, chain = parsed
    sel = 'resn %s and resi %s and chain %s' % (resn, resi, chain)
    try:
        return cmd.get_model(sel).atom
    except Exception:
        return []


def parse_cdpkit_pml(pml_file):
    """Parse a LIGAND_SCOUT pharmacophore PML into a list of feature dicts.

    Exclusion volumes are skipped (they are shape, not interactions).
    Each feature: {id, name, kind, env, points:[(x,y,z), ...]}
      - vector: points = [origin, target] in XML order (already feature-true)
      - point/plane: points = [position] (the ligand pharmacophore point)
    """
    root = ET.parse(pml_file).getroot()
    feats = []
    for ph in root.iter('pharmacophore'):
        for ch in ph:
            if ch.tag == 'volume':
                continue
            name = ch.get('name', '')
            env = [t.strip() for t in (ch.get('envCompound') or '').split(',') if t.strip()]
            pts = []
            if ch.tag == 'vector':
                for tag in ('origin', 'target'):
                    e = ch.find(tag)
                    if e is not None:
                        pts.append((float(e.get('x3')), float(e.get('y3')), float(e.get('z3'))))
            else:
                e = ch.find('position')
                if e is not None:
                    pts.append((float(e.get('x3')), float(e.get('y3')), float(e.get('z3'))))
            if pts:
                feats.append({'id': ch.get('featureId', ''), 'name': name,
                              'kind': ch.tag, 'env': env, 'points': pts})
    return feats


def show_cdpkit_residues(pml_file, radius=0.10, water_radius=0.09,
                         hide_lines=True, tag='cdp', hide_nonpolar=True):
    """Show CDPKit-listed pocket residues (WHOLE residue) and waters as thin sticks.

    The ligand side is already fully shown as sticks; this makes the protein /
    water partners of each interaction visible too, but with a thinner radius
    so they stay subordinate to the ligand.

    Whole residue = sidechain + backbone, so C-alpha, the carbonyl (C=O) and
    the amide N-H are all shown (needed to read peptide-backbone H-bonds).
    Non-polar (C-H) hydrogens are hidden on these residues; polar hydrogens
    (amide N-H, hydroxyl O-H) stay visible. The rest of the chain remains cartoon.
    """
    feats = parse_cdpkit_pml(pml_file)
    tokens = set()
    for f in feats:
        for tok in f['env']:
            if _parse_residue_token(tok):
                tokens.add(tok)
    prot_sels, wat_sels = [], []
    for tok in sorted(tokens):
        resn, resi, chain = _parse_residue_token(tok)
        sel = 'resn %s and resi %s and chain %s' % (resn, resi, chain)
        if resn.upper() in ('HOH', 'WAT', 'DOD'):
            wat_sels.append(sel)
        else:
            prot_sels.append(sel)
    n_prot = n_wat = 0
    if prot_sels:
        # WHOLE residue (no 'and sidechain'): keeps CA, backbone C=O and amide NH
        psel = '(' + ' or '.join(prot_sels) + ')'
        cmd.show('sticks', psel)
        if hide_lines:
            cmd.hide('lines', psel)
        cmd.set('stick_radius', radius, psel)
        if hide_nonpolar:
            hide_nonpolar_h(psel)
        n_prot = len(prot_sels)
    if wat_sels:
        wsel = '(' + ' or '.join(wat_sels) + ')'
        cmd.show('sticks', wsel)
        cmd.set('stick_radius', water_radius, wsel)
        if hide_nonpolar:
            hide_nonpolar_h(wsel)
        n_wat = len(wat_sels)
    print('CDPKit pocket: %d whole residues + %d waters as thin sticks (r=%.2f, nonpolar-H hidden)' %
          (n_prot, n_wat, radius))
    return prot_sels, wat_sels


def draw_cdpkit(pml_file, ligand=None, protein=None, tag='cdp',
                include_hydrophobic=True, label_residues=True,
                show_residues=True, residue_radius=0.10, hide_nonpolar=True, quiet=0):
    """Draw CDPKit LIGAND_SCOUT interactions as colored dashed lines.

    Uses the pharmacophore feature coordinates directly (feature-true):
      - vector HBD/HBA/XBD: origin<->target, both ends land on real atoms.
      - point/plane H/NI/PI/AR: ligand pharmacophore point -> nearest heavy
        atom of each CDPKit-listed pocket residue.

    Creates one distance object per interaction, colored by feature type,
    grouped as '<tag>_interactions'. Safe to call repeatedly (group is reset).

    pml_file : path to the LIGAND_SCOUT pharmacophore .pml
    ligand   : ligand selection ('' -> auto-detect)
    protein  : protein selection (None -> auto-detect)
    """
    if not protein:
        protein = autodetect_protein() or 'protein'
    if not ligand:
        ligand = autodetect_ligand() or 'none'

    _set_globals()
    grp = tag + '_interactions'
    try:
        cmd.delete(grp)
    except Exception:
        pass
    # remove stale helper objects from a previous call
    for nm in cmd.get_names('objects'):
        if nm.startswith(tag + '_') and (nm.endswith('_lbl') or re.search(r'_[ab]_\d+$', nm)
                                         or re.search(r'_lbl_\d+$', nm)):
            try: cmd.delete(nm)
            except Exception: pass

    feats = parse_cdpkit_pml(pml_file)
    prot_atoms = cmd.get_model(protein).atom
    lig_atoms = cmd.get_model(ligand).atom if ligand != 'none' else []
    made = []
    for f in feats:
        fname = f['name']
        if fname == 'H' and not include_hydrophobic:
            continue
        color = _cname(CDPKIT_FEATURE_COLOR.get(fname, 'bad'))
        pairs = []

        if f['kind'] == 'vector' and len(f['points']) >= 2:
            pairs.append((f['points'][0], f['points'][1], ''))
        else:
            ligpt = f['points'][0]
            for tok in f['env']:
                ratoms = _pocket_atoms(tok)
                if not ratoms:
                    continue
                nr = _nearest_heavy(ligpt, ratoms)
                if nr and nr[0] <= 6.0:
                    pairs.append((ligpt, nr[1].coord, tok))

        for j, (pa, pb, tok) in enumerate(pairs):
            idx = len(made) + 1
            nm = '%s_%s_%02d' % (tag, fname, idx)
            pa_obj = '%s_a_%02d' % (tag, idx)
            pb_obj = '%s_b_%02d' % (tag, idx)
            try:
                # unique pseudoatom names per line: PyMOL accumulates atoms
                # added to a same-named object, which would cross-connect lines.
                cmd.pseudoatom(pa_obj, pos=pa, quiet=1)
                cmd.pseudoatom(pb_obj, pos=pb, quiet=1)
                cmd.distance(nm, pa_obj, pb_obj)
                cmd.color(color, nm)
                cmd.hide('labels', nm)
                cmd.hide('everything', pa_obj)
                cmd.hide('everything', pb_obj)
                made.append(nm)
                if label_residues and tok:
                    lbl_obj = '%s_lbl_%02d' % (tag, idx)
                    cmd.pseudoatom(lbl_obj, pos=pb, quiet=1)
                    cmd.label(lbl_obj, '"%s"' % tok.replace('_', ' '))
                    cmd.set('label_color', PALETTE['label'], lbl_obj)
                    cmd.set('label_size', 10, lbl_obj)
                    cmd.hide('everything', lbl_obj)
                    cmd.show('labels', lbl_obj)
                    cmd.group(grp, lbl_obj)
            except Exception:
                continue

    # group the lines and silence their numeric distance labels
    if made:
        cmd.group(grp, ' '.join(made))
    for nm in made:
        try: cmd.set('label_size', 0, nm)
        except Exception: pass

    # reveal the protein / water partners as thin sticks (ligand already shown)
    if show_residues:
        try:
            show_cdpkit_residues(pml_file, radius=residue_radius, tag=tag,
                                 hide_nonpolar=hide_nonpolar)
        except Exception:
            pass

    # ensure ligand and the rest of the protein also hide non-polar H
    if hide_nonpolar:
        try: hide_nonpolar_h(ligand)
        except Exception: pass

    print('CDPKit interactions: %d lines from %d features -> group %s' %
          (len(made), len(feats), grp))
    return made


cmd.extend('apply_style', apply_style)
cmd.extend('ms_cartoon', style_cartoon)
cmd.extend('ms_hbonds', draw_hbonds)
cmd.extend('ms_labels', label_contact_residues)
cmd.extend('ms_cdpkit', draw_cdpkit)
cmd.extend('ms_cdpkit_res', show_cdpkit_residues)
print('apply_maestro_style.py loaded -> run: apply_style [protein], [ligand]')
print('  CDPKit feature-true interactions: ms_cdpkit path/to/pharmacophore.pml')

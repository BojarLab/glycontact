import re
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from glycowork.motif.processing import canonicalize_iupac, rescue_glycans, PDB_TO_IUPAC as map_dict
from glycowork.motif.graph import glycan_to_nxGraph
from glycontact.process import get_global_path, calculate_ring_pucker, _default_stereo, NON_MONO

try:
    import torch
except ImportError:
    raise ImportError(
        "Missing required dependencies for the conformer builder. "
        "Please install glycontact with ML support: pip install glycontact[ml] "
        "or pip install -e git+https://github.com/BojarLab/glycontact.git#egg=glycontact[ml]"
    )

library_path = Path(__file__).parent / 'fragment_library.json'
_RADII = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'S': 1.05, 'P': 1.07}
_MODIFICATIONS = {'S': 'SO3', 'Me': 'MEX', 'Ac': 'ACX', 'PCho': 'PCX'}
_library = None


def _element(name):
    """Element of a PDB atom name, reading names such as H2N or 1HB as hydrogen."""
    return 'H' if name[0] == 'H' or (name[0].isdigit() and 'H' in name) else name[0]


def _parse_pdb(pdb_file):
    """Reads the first model of a PDB file into {residue_number: {'code': residue name, 'atoms': {atom name: xyz}}}."""
    res = {}
    with open(pdb_file) as f:
        for line in f:
            if line.startswith('ENDMDL'):
                break
            if line.startswith(('ATOM', 'HETATM')):
                r = res.setdefault(int(line[22:26]), {'code': line[17:20].strip(), 'atoms': {}})
                r['atoms'].setdefault(line[12:16].strip(), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return res


def _bond_graph(atoms):
    """Covalent bond graph of one residue, bonding atoms closer than 1.2 times the sum of their covalent radii."""
    names = list(atoms)
    xyz = np.array([atoms[a] for a in names])
    r = np.array([_RADII.get(_element(a), 0.76) for a in names])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis = -1)
    g = nx.Graph()
    g.add_nodes_from(names)
    g.add_edges_from((names[i], names[j]) for i, j in np.argwhere(np.triu((d < 1.2 * (r[:, None] + r[None])) & (d > 0.1), 1)))
    return g


def _frame(o, x, y):
    """Orthonormal frame (axes as columns) with origin o, first axis toward x, and y in the plane of the first two axes."""
    e1 = (x - o) / np.linalg.norm(x - o)
    v = (y - o) - np.dot(y - o, e1) * e1
    e2 = v / np.linalg.norm(v)
    return np.stack([e1, e2, np.cross(e1, e2)], 1)


def _angle(a, b, c):
    """Angle a-b-c in degrees."""
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def _dihedral(p0, p1, p2, p3):
    """Dihedral p0-p1-p2-p3 in degrees, signed as calculate_torsion_angle signs it."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _circular_mean(values):
    """Circular mean of angles in degrees."""
    rad = np.radians(np.asarray(values, dtype = float))
    return float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))


def _circular_mode(values, width = 30):
    """Circular mean of the angles (degrees) within width of the most populated width-sized bin, robust to multimodal torsions."""
    v = np.asarray(values, dtype = float)
    centers = np.arange(-180, 180, width / 2)
    peak = centers[np.argmax([(np.abs((v - c + 180) % 360 - 180) < width / 2).sum() for c in centers])]
    return _circular_mean(v[np.abs((v - peak + 180) % 360 - 180) < width])


def _rmsd_matrix(P, Q):
    """Kabsch RMSD between every structure of P [n, k, 3] and every structure of Q [m, k, 3]."""
    P, Q = P - P.mean(1, keepdims = True), Q - Q.mean(1, keepdims = True)
    H = np.einsum('nki,mkj->nmij', P, Q)
    S = np.linalg.svd(H, compute_uv = False)
    S[..., -1] *= np.sign(np.linalg.det(H))
    return np.sqrt(np.clip((P ** 2).sum((1, 2))[:, None] + (Q ** 2).sum((1, 2))[None] - 2 * S.sum(-1), 0, None) / P.shape[1])


def _medoid(X):
    """Index of the structure in X [n, k, 3] (already in a common frame) with the smallest mean RMSD to all others."""
    sub = X[np.random.default_rng(0).choice(len(X), min(len(X), 300), replace = False)]
    return int(np.argmin(np.sqrt(((X[:, None] - sub[None]) ** 2).sum(-1).mean(-1)).mean(1)))


def _next_carbon(pos, atoms):
    """The acceptor carbon that completes psi, by the rule of get_glycosidic_torsions."""
    return pos + 1 if (pos < 6 and 'C6' in atoms) or (pos < 5 and 'C6' not in atoms) else pos - 1


def _exocyclic_joints(g, ring):
    """Rotatable exocyclic carbon-carbon bonds of a residue in chain order, as [a, b, c, d, body] with b-c the bond, a and d heavy atoms on either side, and body the atoms that turn about it."""
    ring, joints = set(ring), []
    def side(b, c):
        h = g.copy()
        h.remove_edge(b, c)
        return nx.node_connected_component(h, c)
    def walk(a, b, c):
        s = side(b, c)
        if s & ring or not any(_element(x) != 'H' for x in s - {c}):
            return
        oxygens = sorted(x for x in g[c] if _element(x) == 'O' and x != b)
        d = oxygens[0] if oxygens else sorted(x for x in g[c] if _element(x) != 'H' and x != b)[0]
        k = len(joints)
        joints.append([a, b, c, d, s - {c}])
        for e in sorted(g[c]):
            if e != b and _element(e) == 'C':
                n = len(joints)
                walk(d if d != e else b, c, e)
                if len(joints) > n:
                    joints[k][4] -= side(c, e) - {e}
    for b in sorted(ring):
        for c in sorted(g[b]):
            if _element(b) == 'C' and _element(c) == 'C' and c not in ring:
                ring_o = sorted(x for x in g[b] if x in ring and _element(x) == 'O')
                walk(ring_o[0] if ring_o else sorted(x for x in g[b] if x in ring)[0], b, c)
    return [[a, b, c, d, sorted(body)] for a, b, c, d, body in joints]


def build_fragment_library(my_path = None, filepath = None, max_variants = 3):
    """Mines rigid monosaccharide fragments, substituents, aglycones, and glycosidic angles from the local PDB cache.
    Each residue code keeps only its dominant heavy-atom set and its majority anomeric chirality, which removes residues whose code does not match their geometry, and codes that then agree in name, ring, heavy atoms, and chirality are merged into one fragment. A fragment's representative is the medoid of its heavy-atom geometry among the instances with the fullest atom set, stored in a frame with the anomeric carbon at the origin, the glycosidic oxygen (O1v, which GlycoShape assigns to the acceptor) on the first axis, and the ring oxygen in the plane of the first two. Ring shapes held by at least 5% of a fragment's instances (and ten instances) become pucker variants.
    Args:
        my_path (str, optional): Folder of glycan PDB folders; defaults to get_global_path().
        filepath (str, optional): Where to write the library as JSON; defaults to the bundled fragment_library.json.
        max_variants (int): Most ring-shape variants per fragment, the dominant shape included.
    Returns:
        dict: The library, as written.
    """
    root = Path(my_path) if my_path is not None else get_global_path()
    inst, agly, subs = defaultdict(list), defaultdict(list), defaultdict(list)
    for pdb in sorted(root.glob('*/*.pdb')):
        res, file_inst, linked = _parse_pdb(pdb), {}, defaultdict(set)
        oxy = [(rn, a, xyz) for rn, r in res.items() for a, xyz in r['atoms'].items() if _element(a) == 'O']
        oxy_xyz = np.array([o[2] for o in oxy]) if oxy else np.zeros((0, 3))
        for rn, r in res.items():
            code, atoms = r['code'], r['atoms']
            if code in NON_MONO:
                hits = [(np.linalg.norm(xyz - atoms[a]), rn2, o, a) for rn2, o, xyz in oxy if rn2 != rn and map_dict.get(res[rn2]['code'], ' ').strip() for a in atoms if _element(a) != 'H']
                if hits and min(hits)[0] < 1.9:
                    _, rn2, o, head = min(hits)
                    subs[code].append({'atoms': atoms, 'head': head, 'o': o, 'host': res[rn2]['atoms'], 'host_code': res[rn2]['code']})
                continue
            if not map_dict.get(code, ' ').strip():
                continue
            best = None
            for c in ('C1', 'C2'):
                if c in atoms and len(oxy):
                    dd = np.linalg.norm(oxy_xyz - atoms[c], axis = 1)
                    k = next((k for k in np.argsort(dd)[:4] if oxy[k][0] != rn), None)
                    if k is not None and dd[k] < 1.75 and (best is None or dd[k] < best[0]):
                        best = (dd[k], c, k)
            if best is None:
                continue
            _, ac, k = best
            acc = res[oxy[k][0]]
            file_inst[rn] = {'atoms': atoms, 'ac': ac, 'o1v': oxy[k][2], 'acc_code': acc['code'], 'oname': oxy[k][1],
                             'cx': acc['atoms'].get('C' + oxy[k][1][1:]), 'src': f"{pdb.parent.name}/{pdb.name}:{rn}"}
            inst[code].append(file_inst[rn])
            linked[oxy[k][0]].add(oxy[k][1])
            if acc['code'] == 'ROH':
                agly['OMe' if 'CH3' in acc['atoms'] else 'OH'].append({'atoms': acc['atoms'], 'o': oxy[k][1], 'host': atoms, 'host_code': code, 'ac': ac})
        for rn, i in file_inst.items():
            i['linked'] = linked[rn]
    families, dropped = {}, {}
    for code, lst in inst.items():
        n_all = len(lst)
        ac = Counter(i['ac'] for i in lst).most_common(1)[0][0]
        lst = [i for i in lst if i['ac'] == ac]
        heavy = Counter(frozenset(a for a in i['atoms'] if _element(a) != 'H') for i in lst)
        hset = max(heavy, key = heavy.get)
        lst = [i for i in lst if frozenset(a for a in i['atoms'] if _element(a) != 'H') == hset]
        g = _bond_graph(lst[0]['atoms'])
        cyc = [c for c in nx.cycle_basis(g.subgraph(hset)) if ac in c]
        ring = sorted(min(cyc, key = len)) if cyc else []
        ring_o = [a for a in g[ac] if a in ring and _element(a) == 'O']
        ring_c = sorted(a for a in g[ac] if a in ring and _element(a) == 'C')
        if not ring_o or not ring_c:
            continue
        chir = np.array([np.sign(np.linalg.det(np.stack([i['atoms'][ring_o[0]] - i['atoms'][ac], i['atoms'][ring_c[0]] - i['atoms'][ac], i['o1v'] - i['atoms'][ac]]))) for i in lst])
        major = 1 if (chir > 0).sum() >= (chir < 0).sum() else -1
        n_heavy = len(lst)
        lst = [i for i, c in zip(lst, chir) if c == major]
        dropped[code] = [n_all, n_all - n_heavy, n_heavy - len(lst)]
        families.setdefault((map_dict[code], tuple(ring), hset, major), []).append((code, lst, ac, ring_o[0], ring))
    lib = {'source': str(root), 'n_files': len(list(root.glob('*/*.pdb'))), 'dropped': dropped, 'fragments': {}, 'theta': {}, 'theta_default': {}, 'aglycones': {}, 'substituents': {}}
    code_of, kept = {}, {}
    for key, members in families.items():
        members.sort(key = lambda m: -len(m[1]))
        code, _, ac, ring_o, ring = members[0]
        rng = np.random.default_rng(list(code.encode()))  # Seeded per family, so adding or splitting one family leaves the samples of all others alone
        lst = [i for m in members for i in m[1]]
        sets = Counter(frozenset(i['atoms']) for i in lst)
        full = max(sets, key = lambda s: (len(s), sets[s]))
        cand = [i for i in lst if frozenset(i['atoms']) == full]
        g = _bond_graph(cand[0]['atoms'])
        joints = _exocyclic_joints(g, ring)
        pendant = {a for j in joints for a in j[4]}
        core = sorted(a for a in key[2] if a not in pendant)
        pop = [lst[k] for k in rng.choice(len(lst), min(len(lst), 300), replace = False)]
        cand = [cand[k] for k in rng.choice(len(cand), min(len(cand), 300), replace = False)]
        rmsd = _rmsd_matrix(np.array([[i['atoms'][a] for a in core] for i in cand]), np.array([[i['atoms'][a] for a in core] for i in pop]))
        reps = [cand[int(np.argmin(np.median(rmsd, 1)))]]
        ring_xyz = np.array([[i['atoms'][a] for a in ring] for i in lst])
        dist = _rmsd_matrix(ring_xyz, np.array([[reps[0]['atoms'][a] for a in ring]]))
        floor = max(10, 0.05 * len(lst))
        while len(reps) < max_variants:
            out = np.where(dist.min(1) > 0.3)[0]
            full_out = np.array([k for k in out if frozenset(lst[k]['atoms']) == full])
            if len(out) < floor or not len(full_out):
                break
            sub = rng.choice(full_out, min(len(full_out), 200), replace = False)
            new = lst[int(sub[np.argmin(np.median(_rmsd_matrix(ring_xyz[sub], ring_xyz[rng.choice(out, min(len(out), 300), replace = False)]), 1))])]
            col = _rmsd_matrix(ring_xyz, np.array([[new['atoms'][a] for a in ring]]))
            if (col[:, 0] < dist.min(1)).sum() < floor:
                break
            reps.append(new)
            dist = np.concatenate([dist, col], 1)
        assign = dist.argmin(1)
        counts = np.bincount(assign, minlength = len(reps))
        names = list(reps[0]['atoms'])
        variants = []
        for v, (rep, cnt) in enumerate(zip(reps, counts)):
            sub = [lst[k] for k in rng.choice(np.where(assign == v)[0], min(cnt, 300), replace = False)]
            A, T = np.array([[i['atoms'][a] for a in ring] for i in sub]), np.array([rep['atoms'][a] for a in ring])
            A0, T0 = A - A.mean(1, keepdims = True), T - T.mean(0)
            U, _, Vt = np.linalg.svd(np.einsum('mki,kj->mij', A0, T0))
            D = np.sign(np.linalg.det(U @ Vt))
            U[..., -1] *= D[:, None]
            vec = np.einsum('mi,mij->mj', np.array([i['o1v'] for i in sub]) - A.mean(1), U @ Vt) + T.mean(0) - rep['atoms'][ac]
            u = (vec / np.linalg.norm(vec, axis = 1, keepdims = True)).mean(0)
            o1v = rep['atoms'][ac] + u / np.linalg.norm(u) * np.linalg.norm(vec, axis = 1).mean()
            F = _frame(rep['atoms'][ac], o1v, rep['atoms'][ring_o])
            df = pd.DataFrame([{'residue_number': 1, 'monosaccharide': code, 'IUPAC': map_dict[code], 'atom_name': a, 'x': p[0], 'y': p[1], 'z': p[2]} for a, p in rep['atoms'].items()])
            try:
                conformation = calculate_ring_pucker(df, 1)['conformation']
            except (ValueError, KeyError, IndexError):
                conformation = 'Unknown'
            variants.append({'n': int(cnt), 'conformation': conformation, 'src': rep['src'], 'o1v': np.round((o1v - rep['atoms'][ac]) @ F, 4).tolist(),
                             'xyz': np.round(np.array([(rep['atoms'][a] - rep['atoms'][ac]) @ F for a in names]), 4).tolist()})
        rep = reps[0]['atoms']
        pendant_o = {a for a in pendant if _element(a) == 'O'}
        for j in joints:
            by_key = defaultdict(list)
            for i in lst:
                if all(a in i['atoms'] for a in j[:4]):
                    by_key['+'.join(sorted(i['linked'] & pendant_o))].append(_dihedral(*[i['atoms'][a] for a in j[:4]]))
            j.append({k: [round(_circular_mode(v), 2), len(v)] for k, v in by_key.items() if len(v) >= 5})
        lib['fragments'][code] = {'code': code, 'codes': [m[0] for m in members], 'iupac': map_dict[code], 'n': len(lst), 'anomeric': ac, 'ring_o': ring_o, 'ring': ring, 'chirality': key[3],
                                  'atoms': names, 'elements': [_element(a) for a in names], 'bonds': sorted(sorted(e) for e in g.edges if e[0] in rep and e[1] in rep),
                                  'h_on': {a: sorted(h for h in g[a] if _element(h) == 'H') for a in names if _element(a) == 'O'},
                                  'joints': [{'atoms': j[:4], 'body': j[4], 'value': j[5].get('', [round(_dihedral(*[rep[a] for a in j[:4]]), 2)])[0], 'linked': {k: v for k, v in j[5].items() if k}} for j in joints],
                                  'ring_rmsd': [round(float(np.median(dist[:, 0])), 3), round(float(np.percentile(dist[:, 0], 95)), 3), round(float((dist[:, 0] > 0.3).mean()), 3)], 'variants': variants}
        code_of.update({m[0]: code for m in members})
        kept[code] = lst
    theta = defaultdict(list)
    for code, lst in kept.items():
        for i in lst:
            if i['cx'] is not None and i['acc_code'] in code_of:
                theta[(code, code_of[i['acc_code']], i['oname'])].append(_angle(i['atoms'][i['ac']], i['o1v'], i['cx']))
    lib['theta'] = {'|'.join(k): [round(float(np.mean(v)), 2), len(v)] for k, v in theta.items()}
    for ac in ('C1', 'C2'):
        vals = [x for k, v in theta.items() if lib['fragments'][k[0]]['anomeric'] == ac for x in v]
        lib['theta_default'][ac] = round(float(np.mean(vals)), 2) if vals else 116.4
    for kind, lst in agly.items():
        rows = []
        for i in lst:
            frag = lib['fragments'].get(code_of.get(i['host_code']))
            if frag is None or i['ac'] != frag['anomeric'] or frag['ring_o'] not in i['host']:
                continue
            head = 'CH3' if kind == 'OMe' else next((a for a in i['atoms'] if _element(a) == 'H'), None)
            if head is None:
                continue
            o, h, c = i['atoms'][i['o']], i['atoms'][head], i['host'][i['ac']]
            F = _frame(o, h, c)
            rows.append({'o': i['o'], 'head': head, 'local': {a: (p - o) @ F for a, p in i['atoms'].items() if a != i['o']}, 'bond': np.linalg.norm(h - o), 'angle': _angle(c, o, h),
                         'value': _dihedral(i['host'][frag['ring_o']], c, o, h), 'chirality': frag['chirality']})
        if not rows:
            continue
        sets = Counter((r['o'], r['head'], tuple(sorted(r['local']))) for r in rows)
        o, head, names = max(sets, key = sets.get)
        rows = [r for r in rows if (r['o'], r['head'], tuple(sorted(r['local']))) == (o, head, names)]
        X = np.array([[r['local'][a] for a in names] for r in rows])
        lib['aglycones'][kind] = {'o': o, 'head': head, 'atoms': list(names), 'elements': [_element(a) for a in names], 'n': len(rows), 'xyz': np.round(X[_medoid(X)], 4).tolist(),
                                  'bond': round(float(np.mean([r['bond'] for r in rows])), 4), 'angle': round(float(np.mean([r['angle'] for r in rows])), 2),
                                  'value': {str(s): round(_circular_mean([r['value'] for r in rows if r['chirality'] == s]), 2) for s in (1, -1) if any(r['chirality'] == s for r in rows)}}
    for kind, lst in subs.items():
        rows = []
        for i in lst:
            n = int(re.sub(r'\D', '', i['o']) or 0)
            nxt = f"C{_next_carbon(n, i['host'])}"
            if f'C{n}' not in i['host'] or nxt not in i['host']:
                continue
            o, h, c = i['host'][i['o']], i['atoms'][i['head']], i['host'][f'C{n}']
            F = _frame(o, h, c)
            rows.append({'head': i['head'], 'pos': n, 'local': {a: (p - o) @ F for a, p in i['atoms'].items()}, 'bond': np.linalg.norm(h - o), 'angle': _angle(c, o, h), 'value': _dihedral(i['host'][nxt], c, o, h)})
        if not rows:
            continue
        sets = Counter((r['head'], tuple(sorted(r['local']))) for r in rows)
        head, names = max(sets, key = sets.get)
        rows = [r for r in rows if (r['head'], tuple(sorted(r['local']))) == (head, names)]
        X = np.array([[r['local'][a] for a in names] for r in rows])
        med = X[_medoid(X)]
        g = _bond_graph(dict(zip(names, med)))
        by_pos = defaultdict(list)
        for r in rows:
            by_pos[r['pos']].append(r['value'])
        lib['substituents'][kind] = {'head': head, 'atoms': list(names), 'elements': [_element(a) for a in names], 'n': len(rows), 'xyz': np.round(med, 4).tolist(), 'bonds': sorted(sorted(e) for e in g.edges),
                                     'bond': round(float(np.mean([r['bond'] for r in rows])), 4), 'angle': round(float(np.mean([r['angle'] for r in rows])), 2),
                                     'value': {str(p): round(_circular_mean(v), 2) for p, v in by_pos.items()}, 'value_default': round(_circular_mean([r['value'] for r in rows]), 2)}
    with open(filepath or library_path, 'w') as f:
        json.dump(lib, f, separators = (',', ':'))
    return lib


def get_fragment_library(filepath = None):
    """Loads the rigid-fragment library written by build_fragment_library, cached after the first call.
    Args:
        filepath (str, optional): A library JSON other than the bundled one.
    Returns:
        dict: The library, with 'index' mapping (monosaccharide, anomer) to a fragment key.
    """
    global _library
    if _library is None or filepath is not None:
        with open(filepath or library_path) as f:
            lib = json.load(f)
        ranked = defaultdict(list)
        for key, frag in lib['fragments'].items():
            name, _, anomer = frag['iupac'].partition('(')
            ranked[(name, anomer[:1])].append((len(frag['ring']) == (5 if name.endswith('f') else 6), frag['n'], key))
        lib['index'] = {k: max(v)[2] for k, v in ranked.items()}
        lib['index'].update({(name + 'f', anomer): key for (name, anomer), key in lib['index'].items() if not name.endswith('f') and len(lib['fragments'][key]['ring']) == 5 and (name + 'f', anomer) not in lib['index']})
        if filepath is not None:
            return lib
        _library = lib
    return _library


def _resolve_monosaccharide(label, anomer, is_root, lib):
    """Splits a glycowork monosaccharide into a fragment, substituents, and an aglycone, e.g. GlcNAc1Me6S at the reducing end into GlcNAc, [(6, 'SO3')], and 'OMe' (Neu5Ac2Me likewise, as its anomeric carbon is C2)."""
    base, mods = label, []
    while (base, anomer) not in lib['index']:
        m = re.search(r'(\d)(S|Me|Ac|PCho)$', base)
        if m is None:
            raise ValueError(f"No fragment for {label}({anomer} in the fragment library")
        base = base[:m.start()]
        mods.append((int(m.group(1)), _MODIFICATIONS[m.group(2)]))
    frag = lib['index'][(base, anomer)]
    methyl = (int(lib['fragments'][frag]['anomeric'][1:]), 'MEX')
    return frag, [m for m in mods[::-1] if not (is_root and m == methyl)], 'OMe' if is_root and methyl in mods else 'OH'


@rescue_glycans
def compile_glycan(glycan, stereo = None):
    """Turns a glycan sequence into a reusable build plan for build_coordinates.
    Residues are rigid fragments from the library, taken in breadth-first order from the reducing end, and linkages follow their donors; a linkage to the reducing end's own anomeric oxygen (sucrose, trehalose) takes the place of the aglycone. Every rotatable exocyclic carbon-carbon bond (hydroxymethyl groups, the glycerol chain of sialic acids, carboxylates) is a pendant torsion; a hydroxymethyl whose O6 carries a linkage turns with that linkage's omega, and all others are free inputs that default to the fragment's own value. Sulfate, methyl, acetyl, and phosphocholine modifications become substituent bodies on their oxygen, and the reducing end carries a hydroxyl or, for 1Me, a methyl aglycone.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' at the reducing end; defaults as elsewhere in glycontact.
    Returns:
        dict: Build plan with 'residues', 'links', 'pendants', per-atom lists ('atom_name', 'element', 'residue_number', 'resname'), 'bonds', and the tensors build_coordinates needs.
    """
    lib = get_fragment_library()
    frags = lib['fragments']
    glycan = canonicalize_iupac(glycan)
    stereo = _default_stereo(glycan, stereo)
    g = glycan_to_nxGraph(glycan)
    res, links, queue = [], [], [([n for n in g.nodes if g.in_degree(n) == 0][0], None, None)]
    while queue:
        node, parent, link = queue.pop(0)
        label = g.nodes[node]['string_labels']
        anomer = stereo[0] if link is None else g.nodes[link]['string_labels'][0]
        frag, mods, agly = _resolve_monosaccharide(label, anomer, link is None, lib)
        tags = [f'{n}{kind}' for n, kind in mods]
        code = next((c for c in frags[frag]['codes'] if all(c + t in map_dict for t in tags) and (len(tags) < 2 or c[:3] + ''.join(sorted(tags)) in map_dict)), frags[frag]['code'])
        r = len(res)
        res.append({'node': node, 'name': label, 'fragment': frag, 'code': code, 'parent': parent, 'link': None, 'position': None, 'mods': mods, 'aglycone': agly if link is None else None})
        if link is not None:
            m = re.search(r'-(\d+)$', g.nodes[link]['string_labels'])
            if m is None:
                raise ValueError(f"Cannot build the ambiguous linkage {g.nodes[link]['string_labels']} in {glycan}")
            res[r].update(link = len(links), position = int(m.group(1)))
            links.append({'node': link, 'label': g.nodes[link]['string_labels'], 'donor': r, 'acceptor': parent, 'position': int(m.group(1))})
        for ln in sorted(g.successors(node)):
            queue.extend((dn, r, ln) for dn in g.successors(ln))
    drop = [set() for _ in res]
    for l in links:
        drop[l['acceptor']] |= set(frags[res[l['acceptor']]['fragment']]['h_on'].get(f"O{l['position']}", []))
    for r, rr in enumerate(res):
        for n, _ in rr['mods']:
            drop[r] |= set(frags[rr['fragment']]['h_on'].get(f'O{n}', []))
    root_link = next((l for l in links if l['acceptor'] == 0 and f"C{l['position']}" == frags[res[0]['fragment']]['anomeric']), None)
    if root_link is not None:
        res[0]['aglycone'] = None
    V = max(len(frags[rr['fragment']]['variants']) for rr in res)
    o6_link = {l['acceptor']: i for i, l in enumerate(links) if l['position'] == 6}
    L = len(links)
    atoms, point, bonds, depth, joints, pendants = [], {}, [], [0], [], []
    def add_atom(r, out_res, resname, name, element, body, local):
        point[(out_res, name)] = len(atoms)
        atoms.append({'res': r, 'residue_number': out_res, 'resname': resname, 'atom_name': name, 'element': element, 'body': body, 'local': local})
    def add_body(anchors):
        depth.append(max(depth[atoms[p]['body']] for p in anchors) + 1)
        return len(depth) - 1
    def add_pendant(a, b, c, bond, angle, value, src, info):
        if src is None:
            src = 3 * L + len(pendants)
            pendants.append(dict(info, default = value))
        child = add_body([a, b, c])
        joints.append({'kind': 'pendant', 'child': child, 'a': a, 'b': b, 'c': c, 'bond': bond, 'angle': np.radians(angle), 'src': src})
        return child
    for r, rr in enumerate(res):
        f = frags[rr['fragment']]
        out = r + 2
        xyz = np.array([v['xyz'] for v in f['variants']] + [f['variants'][0]['xyz']] * (V - len(f['variants'])))
        o1v = np.array([v['o1v'] for v in f['variants']] + [f['variants'][0]['o1v']] * (V - len(f['variants'])))
        idx = {a: k for k, a in enumerate(f['atoms'])}
        if rr['parent'] is None:
            core = 0
        else:
            l, p, pos = rr['link'], rr['parent'], rr['position']
            pf = frags[res[p]['fragment']]
            nxt = _next_carbon(pos, pf['atoms'])
            if any((p + 2, a) not in point for a in (f'O{pos}', f'C{pos}', f'C{nxt}')):
                raise ValueError(f"{res[p]['name']} has no O{pos}/C{pos}/C{nxt} for the {links[l]['label']} linkage of {glycan}")
            ox = point[(p + 2, f'O{pos}')]
            core = add_body([ox, point[(p + 2, f'C{pos}')], point[(p + 2, f'C{nxt}')]])
            ref = xyz[:, idx[f['ring_o']]]
            theta = lib['theta'].get(f"{rr['fragment']}|{res[p]['fragment']}|O{pos}", [lib['theta_default'][f['anomeric']]])[0]
            joints.append({'kind': 'link', 'child': core, 'donor': r, 'cn': point[(p + 2, f'C{nxt}')], 'cx': point[(p + 2, f'C{pos}')], 'ox': ox,
                           'b_co1': np.linalg.norm(o1v, axis = 1), 'b_ref': np.linalg.norm(ref, axis = 1), 'a_ref': np.array([np.radians(_angle(o, np.zeros(3), q)) for o, q in zip(o1v, ref)]),
                           'theta': np.radians(theta), 'phi': 3 * l, 'psi': 3 * l + 1})
        body_of = {a: j for j in f['joints'] for a in j['body']}
        key = '+'.join(sorted({f"O{l['position']}" for l in links if l['acceptor'] == r} & {a for a in body_of if a.startswith('O')}))
        rr['pendant_key'] = key
        for a, el in zip(f['atoms'], f['elements']):
            if a not in drop[r] and a not in body_of:
                add_atom(r, out, rr['code'], a, el, core, xyz[:, idx[a]])
        if r == 0 and root_link is not None:
            add_atom(r, out, rr['code'], f"O{root_link['position']}", 'O', core, o1v)
            bonds.append((point[(out, f['anomeric'])], point[(out, f"O{root_link['position']}")]))
        if rr['parent'] is not None:
            bonds.append((point[(rr['parent'] + 2, f"O{rr['position']}")], point[(out, f['anomeric'])]))
        for j in f['joints']:
            v0, (_, pb, pc, pd) = xyz[0], [idx[x] for x in j['atoms']]
            F = _frame(v0[pc], v0[pd], v0[pb])
            src = 3 * o6_link[r] + 2 if r in o6_link and j['atoms'] == ['O5', 'C5', 'C6', 'O6'] else None
            child = add_pendant(*[point[(out, x)] for x in j['atoms'][:3]], float(np.linalg.norm(v0[pd] - v0[pc])), _angle(v0[pb], v0[pc], v0[pd]), j['linked'].get(key, [j['value']])[0], src, {'residue': r, 'kind': 'exocyclic', 'atoms': j['atoms']})
            for x in j['body']:
                if x not in drop[r]:
                    add_atom(r, out, rr['code'], x, f['elements'][idx[x]], child, np.repeat(((v0[idx[x]] - v0[pc]) @ F)[None], V, 0))
        bonds.extend((point[(out, x)], point[(out, y)]) for x, y in f['bonds'] if (out, x) in point and (out, y) in point)
        if rr['aglycone'] is not None:
            ag = lib['aglycones'][rr['aglycone']]
            add_atom(r, 1, 'ROH', ag['o'], 'O', core, o1v)
            a, b, c = point[(out, f['ring_o'])], point[(out, f['anomeric'])], point[(1, ag['o'])]
            child = add_pendant(a, b, c, ag['bond'], ag['angle'], ag['value'].get(str(f['chirality']), next(iter(ag['value'].values()))), None, {'residue': r, 'kind': 'aglycone', 'atoms': [f['ring_o'], f['anomeric'], ag['o'], ag['head']]})
            for x, el, p in zip(ag['atoms'], ag['elements'], ag['xyz']):
                add_atom(r, 1, 'ROH', x, el, child, np.repeat(np.array(p)[None], V, 0))
            bonds.extend([(b, c)] + [(c, point[(1, x)]) for x in ag['atoms'] if x == ag['head']] + [(point[(1, ag['head'])], point[(1, x)]) for x in ag['atoms'] if x != ag['head']])
    n_sugar = len(res) + 2
    for r, rr in enumerate(res):
        f = frags[rr['fragment']]
        for n, kind in rr['mods']:
            if kind not in lib['substituents']:
                raise ValueError(f"No {kind} substituent in the fragment library for {rr['name']}")
            sub = lib['substituents'][kind]
            nxt = _next_carbon(n, f['atoms'])
            o = f'O{n}' if (r + 2, f'O{n}') in point else f'O{n}A'  # a uronic acid's C6 carboxylate is O6A/O6B, and a 6-O-methyl ester sits on O6A, the joint's reference atom
            if any((r + 2, x) not in point for x in (o, f'C{n}', f'C{nxt}')):
                raise ValueError(f"{rr['name']} has no O{n}/C{n}/C{nxt} for its {kind} substituent")
            a, b, c = point[(r + 2, f'C{nxt}')], point[(r + 2, f'C{n}')], point[(r + 2, o)]
            child = add_pendant(a, b, c, sub['bond'], sub['angle'], sub['value'].get(str(n), sub['value_default']), None, {'residue': r, 'kind': 'substituent', 'atoms': [f'C{nxt}', f'C{n}', o, sub['head']]})
            out = n_sugar
            n_sugar += 1
            for x, el, p in zip(sub['atoms'], sub['elements'], sub['xyz']):
                add_atom(r, out, kind, x, el, child, np.repeat(np.array(p)[None], V, 0))
            bonds.extend([(c, point[(out, sub['head'])])] + [(point[(out, x)], point[(out, y)]) for x, y in sub['bonds']])
    levels = []
    for d in range(1, max(depth) + 1):
        lv = {}
        pend = [j for j in joints if j['kind'] == 'pendant' and depth[j['child']] == d]
        link = [j for j in joints if j['kind'] == 'link' and depth[j['child']] == d]
        if pend:
            lv['pendant'] = {k: torch.tensor(np.array([j[k] for j in pend])) for k in ('child', 'a', 'b', 'c', 'bond', 'angle', 'src')}
        if link:
            lv['link'] = {k: torch.tensor(np.array([j[k] for j in link])) for k in ('child', 'donor', 'cn', 'cx', 'ox', 'b_co1', 'b_ref', 'a_ref', 'theta', 'phi', 'psi')}
        levels.append(lv)
    for l in links:
        l['omega_default'] = next((j['linked'].get(res[l['acceptor']]['pendant_key'], [j['value']])[0] for j in frags[res[l['acceptor']]['fragment']]['joints'] if j['atoms'] == ['O5', 'C5', 'C6', 'O6']), 0.0) if l['position'] == 6 else 0.0
    tensors = {'local': torch.tensor(np.stack([a['local'] for a in atoms], 1)), 'point_body': torch.tensor([a['body'] for a in atoms]), 'point_res': torch.tensor([a['res'] for a in atoms]),
               'pendant_default': torch.tensor(np.radians([p['default'] for p in pendants])), 'levels': levels}
    return {'glycan': glycan, 'stereo': stereo, 'residues': res, 'links': links, 'pendants': pendants, 'n_bodies': len(depth),
            'n_variants': [len(frags[rr['fragment']]['variants']) for rr in res], 'puckers': [[v['conformation'] for v in frags[rr['fragment']]['variants']] for rr in res],
            'atom_name': [a['atom_name'] for a in atoms], 'element': [a['element'] for a in atoms], 'residue_number': [a['residue_number'] for a in atoms],
            'resname': [a['resname'] for a in atoms], 'atom_res': [a['res'] for a in atoms], 'bonds': bonds, 'tensors': tensors}


def _nerf(a, b, c, bond, angle, torsion):
    """Batched natural extension reference frame: the point d with |cd| = bond, angle bcd = angle, and dihedral abcd = torsion (radians)."""
    bc = torch.nn.functional.normalize(c - b, dim = -1)
    n = torch.nn.functional.normalize(torch.cross(b - a, bc, dim = -1), dim = -1)
    m = torch.cross(n, bc, dim = -1)
    return c + bond[..., None] * (-torch.cos(angle)[..., None] * bc + (torch.sin(angle) * torch.cos(torsion))[..., None] * m + (torch.sin(angle) * torch.sin(torsion))[..., None] * n)


def _frames(o, x, y):
    """Batched _frame: rotation matrices with origin o, first axis toward x, and y in the plane of the first two axes."""
    e1 = torch.nn.functional.normalize(x - o, dim = -1)
    e2 = torch.nn.functional.normalize((y - o) - torch.sum((y - o) * e1, -1, keepdim = True) * e1, dim = -1)
    return torch.stack([e1, e2, torch.cross(e1, e2, dim = -1)], -1)


def build_coordinates(plan, torsions, pendants = None, puckers = None):
    """Builds all-atom conformers for a batch of torsion sets at once, differentiably.
    The only sequential loop runs over the depth of the kinematic tree; each level places every conformer's bodies at that depth in one batched step. Glycosidic torsions follow get_glycosidic_torsions exactly: phi over (ring O', C1', Ox, Cx), psi over (C1', Ox, Cx, Cx±1), and omega over (O6, C6, C5, O5).
    Args:
        plan (dict): Output of compile_glycan.
        torsions (torch.Tensor): [B, L, 3] phi, psi, and omega in radians, in plan['links'] order; omega is read only for linkages to O6.
        pendants (torch.Tensor, optional): [B, P] free pendant torsions of plan['pendants'] in radians; defaults to each fragment's own.
        puckers (torch.Tensor, optional): [B, R] long, the ring-shape variant of each residue (see plan['puckers']); defaults to the dominant shape.
    Returns:
        torch.Tensor: [B, N, 3] coordinates in plan atom order.
    """
    T = plan['tensors']
    B, dev, dt = torsions.shape[0], torsions.device, torsions.dtype
    cast = lambda x: x.to(device = dev, dtype = dt)
    tv = torch.cat([torsions.reshape(B, -1), cast(T['pendant_default']).expand(B, -1) if pendants is None else pendants], 1)
    local = cast(T['local'])
    if puckers is None:
        local = local[0].expand(B, -1, -1)
    else:
        puckers = puckers.to(dev)
        local = local[puckers[:, T['point_res'].to(dev)], torch.arange(local.shape[1], device = dev)]
    body = T['point_body'].to(dev)
    R = torch.zeros(B, plan['n_bodies'], 3, 3, device = dev, dtype = dt)
    t = torch.zeros(B, plan['n_bodies'], 3, device = dev, dtype = dt)
    R[:, 0] = torch.eye(3, device = dev, dtype = dt)
    place = lambda p: torch.einsum('bkij,bkj->bki', R[:, body[p]], local[:, p]) + t[:, body[p]]
    for lv in T['levels']:
        if 'pendant' in lv:
            q = {k: v.to(dev) for k, v in lv['pendant'].items()}
            a, b, c = place(q['a']), place(q['b']), place(q['c'])
            d = _nerf(a, b, c, cast(q['bond']), cast(q['angle']), tv[:, q['src']])
            R[:, q['child']] = _frames(c, d, b)
            t[:, q['child']] = c
        if 'link' in lv:
            q = {k: v.to(dev) for k, v in lv['link'].items()}
            sel = (lambda x: cast(x)[:, 0]) if puckers is None else (lambda x: cast(x)[torch.arange(len(q['donor']), device = dev), puckers[:, q['donor']]])
            cn, cx, ox = place(q['cn']), place(q['cx']), place(q['ox'])
            c1 = _nerf(cn, cx, ox, sel(q['b_co1']), cast(q['theta']), tv[:, q['psi']])
            ref = _nerf(cx, ox, c1, sel(q['b_ref']), sel(q['a_ref']), tv[:, q['phi']])
            R[:, q['child']] = _frames(c1, ox, ref)
            t[:, q['child']] = c1
    return torch.einsum('bnij,bnj->bni', R[:, body], local) + t[:, body]


def graph_to_torsions(plan, graphs):
    """Reads phi, psi, and omega (degrees) off glycowork graphs of the plan's glycan into the torsion tensor build_coordinates takes.
    Linkage nodes are matched by node index, which glycan_to_nxGraph and get_structure_graph share for the same canonical sequence, or else by their path of labels to the reducing end; a missing omega on a 1-6 linkage takes the acceptor's default.
    Args:
        plan (dict): Output of compile_glycan.
        graphs (nx.DiGraph or list): One graph or a list of graphs carrying phi_angle, psi_angle, and omega_angle on linkage nodes.
    Returns:
        torch.Tensor: [B, L, 3] torsions in radians (float64).
    """
    graphs = [graphs] if isinstance(graphs, nx.Graph) else graphs
    out, ref = np.zeros((len(graphs), len(plan['links']), 3)), None
    def path(G, n):
        labels = []
        while n is not None:
            labels.append(G.nodes[n].get('string_labels'))
            n = next(iter(G.predecessors(n)), None)
        return tuple(labels)
    for b, G in enumerate(graphs):
        nodes = [l['node'] if l['node'] in G and G.nodes[l['node']].get('string_labels') == l['label'] else None for l in plan['links']]
        if None in nodes:
            ref = glycan_to_nxGraph(plan['glycan']) if ref is None else ref
            by_path = {path(G, n): n for n in G.nodes if n % 2 == 1}
            nodes = [by_path.get(path(ref, l['node'])) for l in plan['links']]
            if None in nodes:
                raise ValueError(f"Graph {b} does not have the linkages of {plan['glycan']}")
        for l, (link, n) in enumerate(zip(plan['links'], nodes)):
            node = G.nodes[n]
            omega = node.get('omega_angle')
            out[b, l] = [node['phi_angle'], node['psi_angle'], omega if omega is not None and omega == omega and link['position'] == 6 else link['omega_default']]
    return torch.tensor(np.radians(out))


def coordinates_to_df(plan, xyz):
    """Turns one built conformer into a coordinate table in extract_3D_coordinates' layout, ready for df_to_pdb_content or get_annotation.
    Args:
        plan (dict): Output of compile_glycan.
        xyz (torch.Tensor or np.ndarray): [N, 3] coordinates of one conformer.
    Returns:
        pd.DataFrame: One row per atom; the aglycone is residue 1 (ROH), sugars follow from 2 in plan order, and substituents come last.
    """
    xyz = xyz.detach().cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz)
    df = pd.DataFrame({'record_name': 'ATOM', 'atom_name': plan['atom_name'], 'monosaccharide': plan['resname'], 'chain_id': 'X', 'residue_number': plan['residue_number'],
                       'x': xyz[:, 0].astype(float), 'y': xyz[:, 1].astype(float), 'z': xyz[:, 2].astype(float), 'occupancy': 1.0, 'temperature_factor': 0.0, 'element': plan['element']})
    df = df.sort_values('residue_number', kind = 'stable').reset_index(drop = True)
    df.insert(1, 'atom_number', range(1, len(df) + 1))
    return df


def get_neighbor_pairs(plan, exclude = 3, heavy_only = False):
    """Lists the atom pairs whose distance can change between conformers: the static half of a neighbour list, computed once per plan.
    Pairs inside one rigid body never move relative to each other and pairs up to exclude bonds apart are covalent geometry, so both are left out; pairs exactly three bonds apart are flagged for 1-4 scaling when exclude is below three.
    Args:
        plan (dict): Output of compile_glycan.
        exclude (int): Leave out pairs up to this many bonds apart.
        heavy_only (bool): Keep only pairs of non-hydrogen atoms.
    Returns:
        dict: 'i' and 'j' (long tensors of atom indices) and 'is_14' (bool tensor).
    """
    n = len(plan['atom_name'])
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(plan['bonds'])
    sep = np.full((n, n), max(exclude, 3) + 1)
    for i, lengths in nx.all_pairs_shortest_path_length(g, cutoff = max(exclude, 3)):
        sep[i, list(lengths)] = list(lengths.values())
    body = plan['tensors']['point_body'].numpy()
    keep = np.triu(body[:, None] != body[None], 1) & (sep > exclude)
    if heavy_only:
        heavy = np.array([e != 'H' for e in plan['element']])
        keep &= heavy[:, None] & heavy[None]
    i, j = np.nonzero(keep)
    return {'i': torch.from_numpy(i), 'j': torch.from_numpy(j), 'is_14': torch.from_numpy(sep[i, j] == 3)}


def neighbor_list(xyz, pairs, cutoff = 8.0, chunk_size = 1024):
    """Marks which candidate pairs lie within cutoff in each conformer: the dynamic half of a neighbour list.
    Args:
        xyz (torch.Tensor): [B, N, 3] coordinates from build_coordinates.
        pairs (dict): Output of get_neighbor_pairs.
        cutoff (float): Distance cutoff in Å.
        chunk_size (int): Conformers per chunk, which bounds memory.
    Returns:
        torch.Tensor: [B, P] bool mask over pairs['i'], pairs['j'].
    """
    i, j = pairs['i'].to(xyz.device), pairs['j'].to(xyz.device)
    return torch.cat([(x[:, i] - x[:, j]).norm(dim = -1) < cutoff for x in xyz.split(chunk_size)])


def find_clashes(plan, xyz, cutoff = 2.0, heavy_only = True, pairs = None, chunk_size = 1024):
    """Counts steric clashes per conformer: atom pairs in different rigid bodies, more than three bonds apart, and closer than cutoff.
    Args:
        plan (dict): Output of compile_glycan.
        xyz (torch.Tensor): [B, N, 3] coordinates from build_coordinates.
        cutoff (float): Clash distance in Å.
        heavy_only (bool): Ignore hydrogens.
        pairs (dict, optional): A precomputed get_neighbor_pairs result, to reuse across calls.
        chunk_size (int): Conformers per chunk, which bounds memory.
    Returns:
        tuple: (clash counts [B], closest such distance [B]) as torch tensors.
    """
    pairs = get_neighbor_pairs(plan, heavy_only = heavy_only) if pairs is None else pairs
    i, j = pairs['i'].to(xyz.device), pairs['j'].to(xyz.device)
    if not len(i):
        return torch.zeros(len(xyz), dtype = torch.long, device = xyz.device), torch.full((len(xyz),), float('inf'), device = xyz.device)
    d = [(x[:, i] - x[:, j]).norm(dim = -1) for x in xyz.split(chunk_size)]
    return torch.cat([(c < cutoff).sum(-1) for c in d]), torch.cat([c.min(-1).values for c in d])


def choose_rotamers(plan, torsions, pendants = None, puckers = None, cutoff = 2.0, rounds = 3, pairs = None):
    """Moves side chains and ring shapes out of steric clashes: in each conformer with heavy-atom clashes, every pendant torsion that moves one atom of a clashing pair is set to whichever of its current value and the three staggered rotamers (60°, 180°, -60°) leaves the fewest clashes, and then every residue with several ring-shape variants that moves an atom of a clashing pair is set to whichever variant leaves the fewest.
    Moves are tried one at a time, for all clashing conformers at once, for a few rounds. A move is kept only when it strictly lowers its conformer's clash count, so clash-free conformers keep their side chains and dominant ring shapes. Plain side chains are tried before pendants that carry a linked branch (C4-C5 of an O5-linked furanose, say), which move that whole branch, and ring shapes, which move the residue and everything beyond it, come last.
    Args:
        plan (dict): Output of compile_glycan.
        torsions (torch.Tensor): [B, L, 3] glycosidic torsions in radians, as for build_coordinates.
        pendants (torch.Tensor, optional): [B, P] starting pendant torsions in radians; defaults to each fragment's own.
        puckers (torch.Tensor, optional): [B, R] long, starting ring-shape variants, as for build_coordinates; defaults to the dominant shapes.
        cutoff (float): Clash distance in Å, as for find_clashes.
        rounds (int): Passes over the pendants and residues involved in clashes.
        pairs (dict, optional): A precomputed get_neighbor_pairs(plan, heavy_only = True) result, to reuse across calls.
    Returns:
        tuple: ([B, P] pendant torsions in radians, [B, R] long ring-shape variants), to pass to build_coordinates as pendants and puckers.
    """
    T, B, L, dev = plan['tensors'], torsions.shape[0], len(plan['links']), torsions.device
    pend = T['pendant_default'].to(device = dev, dtype = torsions.dtype).expand(B, -1).clone() if pendants is None else pendants.clone()
    puck = torch.zeros(B, len(plan['residues']), dtype = torch.long, device = dev) if puckers is None else puckers.to(dev).clone()
    if not B:
        return pend, puck
    pairs = get_neighbor_pairs(plan, heavy_only = True) if pairs is None else pairs
    body = T['point_body']
    under, branch = torch.zeros(len(plan['pendants']), plan['n_bodies'], dtype = torch.bool), []
    for lv in T['levels']:
        for kind, anchor in (('pendant', 'c'), ('link', 'ox')):
            if kind in lv:
                child = lv[kind]['child']
                under[:, child] |= under[:, body[lv[kind][anchor]]]
                if kind == 'pendant':
                    free = lv[kind]['src'] >= 3 * L
                    under[lv[kind]['src'][free] - 3 * L, child[free]] = True
                else:
                    branch.extend(child.tolist())
    flip = (under[:, body[pairs['i']]] ^ under[:, body[pairs['j']]]).to(dev)
    beyond = torch.eye(len(plan['residues']), dtype = torch.bool)
    for r in range(1, len(plan['residues'])):
        beyond[plan['residues'][r]['parent']] |= beyond[r]
    atom_res = torch.tensor(plan['atom_res'])
    ring = ((beyond[:, atom_res[pairs['i']]] | beyond[:, atom_res[pairs['j']]]) & torch.tensor([n > 1 for n in plan['n_variants']])[:, None]).to(dev)
    carries = under[:, branch].any(1).tolist() if branch else [False] * len(plan['pendants'])
    i, j = pairs['i'].to(dev), pairs['j'].to(dev)
    stagger = torch.tensor(np.radians([60.0, 180.0, -60.0]), device = dev, dtype = torsions.dtype)
    for _ in range(rounds):
        xyz = build_coordinates(plan, torsions, pend, puck)
        clash = (xyz[:, i] - xyz[:, j]).norm(dim = -1) < cutoff
        bad = torch.nonzero(clash.any(1)).flatten()
        if not len(bad):
            break
        moved = False
        moves = [(pend, k, stagger) for k in sorted(torch.nonzero((flip & clash[bad].any(0)).any(1)).flatten().tolist(), key = lambda k: carries[k])]
        moves += [(puck, r, torch.arange(plan['n_variants'][r], device = dev)) for r in torch.nonzero((ring & clash[bad].any(0)).any(1)).flatten().tolist()]
        for state, k, values in moves:
            cand = torch.cat([state[bad, k:k + 1], values.expand(len(bad), -1)], 1)
            m = cand.shape[1]
            trial = [pend[bad].repeat(m, 1), puck[bad].repeat(m, 1)]
            trial[state is puck][:, k] = cand.T.reshape(-1)
            xyz = build_coordinates(plan, torsions[bad].repeat(m, 1, 1), *trial)
            best = find_clashes(plan, xyz, cutoff, pairs = pairs)[0].reshape(m, -1).argmin(0)
            state[bad, k] = cand[torch.arange(len(bad), device = dev), best]
            moved = moved or bool((best > 0).any())
        if not moved:
            break
    return pend, puck

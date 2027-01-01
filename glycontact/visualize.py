import networkx as nx
import numpy as np
# imageio, py3Dmol, IPython, and scipy.stats load in the functions that use them, as together they cost a second and a half of import glycontact
import viscose as vc
from pathlib import Path
from scipy.cluster import hierarchy
from collections import Counter, defaultdict
from typing import Dict, Tuple, List, Optional
from glycontact.process import (inter_structure_variability_table, get_structure_graph, structure_graphs, df_to_pdb_content,
                                monosaccharide_preference_structure, map_dict, get_example_pdb, extract_3D_coordinates, C2_PATTERN, NON_MONO, _finish)
from glycowork.glycan_data.stats import cohen_d, get_alphaN
from glycowork.motif.draw import GlycoDraw, sugar_dict, col_dict_base
from glycowork.motif.processing import canonicalize_iupac, rescue_glycans
from glycowork.motif.graph import compare_glycans, subgraph_isomorphism
from glycowork.motif.tokenization import get_core


def draw_contact_map(act, filepath='', size = 0.5, return_plot=False, vmin=None, vmax=None, palette=None) :
    """Visualizes an atom contact map as a heatmap, with the closest contacts darkest.
    Args:
        act (pd.DataFrame): The atom contact table from make_atom_contact_table()
        filepath (str, optional): Path to save the figure (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
        size (float, optional): Text size for the plot. Defaults to 0.5.
        return_plot (bool, optional): If True, returns the plot object instead of showing it. Defaults to False.
        vmin (float, optional): Value at the dark end of the color scale. If None, the table's smallest.
        vmax (float, optional): Value at the pale end of the color scale. If None, the table's largest.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        viscose.Axes or None: Heatmap axes if return_plot is True, whose figure is their .figure; None otherwise.
    """
    fig, ax = vc.subplots(figsize=(6.4, 4.8), palette=palette)
    ax.heatmap(act, act.columns, act.index, cmap="sequential_r", vmin=vmin, vmax=vmax, labels_right=False, show_all=True, colorbar=True)
    ax.set_tick_size(11 * size)
    if filepath:
        fig.save(filepath)
    if return_plot:
        return ax
    fig.show(viewer=not filepath)


def make_gif(prefix, tables, palette=None):
    """Creates an animated GIF from a series of contact map visualizations, all on one color scale.
    Args:
        prefix (str): Prefix for the output filename.
        tables (list): List of contact tables to animate, one per frame.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        None: Displays the resulting GIF animation.
    """
    if not len(tables):
        return
    import imageio
    from IPython.display import Image, display
    output_path = f'{prefix}_animation.gif'
    vmin, vmax = min(np.nanmin(table.values) for table in tables), max(np.nanmax(table.values) for table in tables)
    images = [draw_contact_map(table, return_plot=True, vmin=vmin, vmax=vmax, palette=palette).figure.to_rgba(100.0)[..., :3] for table in tables]
    imageio.mimsave(output_path, images, duration=0.2, loop=0)
    display(Image(filename=output_path))


def show_correlations(corr_df,font_size=1,filepath='',palette=None):
    """Visualizes a correlation matrix as a heatmap.
    Args:
        corr_df (pd.DataFrame): Correlation matrix as a DataFrame.
        font_size (float, optional): Font size for the plot, as a multiple of the usual one. Defaults to 1.
        filepath (str, optional): Path to save the figure (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        None: Displays the heatmap.
    """
    # Visualize the correlation matrix as a heatmap
    fig, ax = vc.subplots(figsize=(10, 8), palette=palette)
    ax.heatmap(corr_df, corr_df.columns, corr_df.index, cmap='diverging', vmin=-1, vmax=1, labels_right=False, show_all=True, colorbar=True,
               annot=True, fmt=".2f", annot_size=10 * font_size)
    ax.set_tick_size(11 * font_size)
    ax.set_title('Correlation Matrix of Distances')
    _finish(fig, filepath)


def show_correlation_dendrogram(corr_df, font_size = 1, filepath = '', palette = None):
    """Creates a hierarchical clustering dendrogram from a correlation matrix.
    Args:
        corr_df (pd.DataFrame): Correlation matrix as a DataFrame.
        font_size (float, optional): Font size for the plot, as a multiple of the usual one. Defaults to 1.
        filepath (str, optional): Path to save the figure (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        dict: Dictionary mapping cluster names, as scipy gives them (C1, C2, and so on), to lists of monosaccharides in each cluster.
    """
    fig, ax = vc.subplots(figsize=(10, 8), palette=palette)
    linkage = hierarchy.linkage(corr_df.values, method='ward')
    dendrogram = hierarchy.dendrogram(linkage, labels=corr_df.columns, no_plot=True)
    # Group results by cluster
    monolist = dendrogram['ivl']
    clustlist = dendrogram['leaves_color_list']
    res_dict = {color: [] for color in set(clustlist)}
    for mono, clust in zip(monolist, clustlist):
        res_dict[clust].append(mono)
    # Each cluster gets its own color, and the links above the clusters (scipy's C0) stay in the background
    clusters = sorted(set(dendrogram['color_list']) - {'C0'})
    cluster_colors = dict(zip(clusters, ax.pal.contrast(len(clusters))))
    ax.dendrogram(dendrogram['icoord'], dendrogram['dcoord'], n=len(monolist), labels=monolist, scale=True, show_all=True,
                  colors=[cluster_colors.get(clust, 'muted') for clust in dendrogram['color_list']])
    ax.set_tick_size(11 * font_size)
    ax.set_title('Hierarchical Clustering Dendrogram')
    ax.set_xlabel('Residue')
    ax.set_ylabel('Distance')
    _finish(fig, filepath)
    return res_dict


def plot_monosaccharide_instability(glycan, filepath='', mode='sum', palette=None):
    """Plots monosaccharide variability across different clusters of a glycan.
    Args:
        glycan (str): IUPAC glycan sequence.
        filepath (str, optional):  Path prefix for output file. If empty, no file is saved.
        mode (str, optional): Method for aggregating variability ('sum' or 'mean'). Defaults to 'sum'.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        None: Displays the plot and optionally saves to file.
    """
    variability_table = inter_structure_variability_table(glycan)
    stability_scores = (variability_table.sum() if mode == 'sum' else variability_table.mean())
    sorted_scores = sorted(stability_scores.items(), key=lambda x: x[1])
    fig, ax = vc.subplots(figsize=(12, 6), palette=palette)
    bars, labels = zip(*sorted_scores)
    ax.bar(bars, labels)
    ax.set_xlabel('Monosaccharides')
    ax.set_ylabel('Variability score')
    _finish(fig, f'{filepath}{glycan}_instabilities.pdf' if filepath else '')


def plot_glycan_score(glycan, score_list=[], attribute="SASA", filepath='') :
    """Displays a glycan structure with monosaccharides highlighted according to a score.
    Args:
        glycan (str): IUPAC glycan sequence.
        score_list (list, optional): List of values for highlighting monosaccharides.
                                   If empty, uses values from the structure graph.
        attribute (str, optional): Attribute to use from structure graph if score_list is empty.
                                 Defaults to "SASA".
        filepath (str, optional): Path prefix for output file. If empty, no file is saved.
    Returns:
        GlycoDraw: The rendered glycan drawing object.
    """
    glycan = canonicalize_iupac(glycan)
    if not score_list:
        ggraph = get_structure_graph(glycan)
        scores = np.array(list(nx.get_node_attributes(ggraph, attribute).values()))
    else:
        scores = np.array(score_list[:glycan.count('(') + 1])  # One value per monosaccharide; a trailing -R value is dropped
    # Normalize scores
    score_range = scores.max() - scores.min()
    normalized_scores = (scores - scores.min()) / score_range if score_range > 0 else np.zeros_like(scores)
    filepath = f"{filepath}{glycan}_highlighted.pdf" if filepath else ''
    return GlycoDraw(glycan, per_residue=normalized_scores.tolist(), filepath=filepath)


def show_monosaccharide_preference_structure(df, monosaccharide, threshold, mode='default', filepath='', palette=None):
    """Visualizes preference statistics for a specific monosaccharide type.
    Args:
        df (pd.DataFrame): Monosaccharide distance table.
        monosaccharide (str): Target monosaccharide type.
        threshold (float): Distance threshold for interactions.
        mode (str, optional): Analysis mode ('default', 'monolink', or 'monosaccharide').
                            Defaults to 'default'.
        filepath (str, optional): Path to save the figure (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        None: Displays a histogram of monosaccharide preferences.
    """
    res_dict = monosaccharide_preference_structure(df, monosaccharide, threshold, mode)
    value_counts = Counter(res_dict.values())
    # Plotting the histogram
    fig, ax = vc.subplots(figsize=(6.4, 4.8), palette=palette)
    ax.bar(list(value_counts.keys()), list(value_counts.values()))
    ax.set_xlabel('Values')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Frequency of Encountered Values for {monosaccharide} above {threshold}')
    _finish(fig, filepath)


def add_snfg_symbol(view, center, mono_name, alpha=1.0):
    """Adds a 3D Symbol Nomenclature for Glycans (SNFG) representation to a py3Dmol view.
    Args:
        view (py3Dmol.view): The py3Dmol view object.
        center (numpy.ndarray): 3D coordinates for the center of the symbol.
        mono_name (str): Name of the monosaccharide (e.g., 'Neu5Ac', 'Gal', 'GlcNAc').
        alpha (float, optional): Transparency level (0.0-1.0). Defaults to 1.0.
    Returns:
        None: Modifies the view object in-place.
    """
    # Map glycowork SNFG shape families onto the 3D primitives we can render
    shape_3d = {'Hex': 'sphere', 'HexNAc': 'cube', 'HexN': 'cube', 'HexA': 'diamond', 'dNon': 'diamond',
                'ddNon': 'diamond', 'dHex': 'cone', 'dHexNAc': 'cone', 'ddHex': 'cone'}
    entry = sugar_dict.get(mono_name) or sugar_dict.get(get_core(mono_name))
    if entry is None or entry[0] not in shape_3d:
        return  # Skip if monosaccharide has no 3D primitive
    symbol_spec = {'shape': shape_3d[entry[0]]}
    color = col_dict_base[entry[1]]
    # Make reference structure slightly transparent to distinguish
    # Add the appropriate shape based on SNFG specification
    if symbol_spec['shape'] == 'sphere':
        view.addSphere({
            'center': {'x': center[0], 'y': center[1], 'z': center[2]},
            'radius': 0.7,  # Larger than atom spheres
            'color': color,
            'alpha': alpha
        })
    elif symbol_spec['shape'] == 'cube':
        # Create cube using eight vertices and faces
        size = 1.0  # Size of cube
        view.addBox({
            'center': {'x': center[0], 'y': center[1], 'z': center[2]},
            'dimensions': {'w': size, 'h': size, 'd': size},
            'color': color,
            'alpha': alpha
        })
    elif symbol_spec['shape'] == 'diamond':
        # Create an octahedron (diamond) using cylinders for edges
        size = 0.8  # Adjust size
        # Define the six vertices of an octahedron relative to the center
        vertices = np.array([
            [center[0] + size, center[1], center[2]],       # +X
            [center[0] - size, center[1], center[2]],       # -X
            [center[0], center[1] + size, center[2]],       # +Y
            [center[0], center[1] - size, center[2]],       # -Y
            [center[0], center[1], center[2] + size],       # +Z
            [center[0], center[1], center[2] - size]        # -Z
        ])
        # Define the 12 edges by specifying pairs of vertices
        edges = [
            (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 4), (2, 5),
            (3, 4), (3, 5)
        ]
        # Add thin cylinders for edges
        for edge in edges:
            start = vertices[edge[0]]
            end = vertices[edge[1]]
            view.addCylinder({
                'start': {'x': start[0], 'y': start[1], 'z': start[2]},
                'end': {'x': end[0], 'y': end[1], 'z': end[2]},
                'radius': 0.1,
                'color': color,
                'opacity': alpha
            })
    elif symbol_spec['shape'] == 'cone':
        # Create a cone using addArrow
        size = 0.8  # Adjust size
        height = size * 1.5
        radius = size / 2
        # Define the direction of the cone (e.g., along the +Z axis)
        direction = np.array([0, 1, 0])
        # Define start and end points
        start = center.tolist()
        end = (center + direction * height).tolist()
        view.addArrow({
            'start': {'x': start[0], 'y': start[1], 'z': start[2]},
            'end': {'x': end[0], 'y': end[1], 'z': end[2]},
            'radius': radius,  # Controls the base radius of the cone
            'mid': 0.01,      # Make arrow almost entirely cone
            'color': color, 'alpha': alpha, 'resolution': 32  # Higher resolution for smoother cone
        })


def _do_3d_plotting(pdb_file, coords, labels, view=None, color='', bond_color=None, alpha=1.0, show_snfg=True,
                    show_labels=False, show_volume=False, pos='ref'):
    """Internal function for 3D plotting of a glycan structure.
    Args:
        pdb_file (str): Path to PDB file.
        coords (numpy.ndarray): Nx3 array of atomic coordinates.
        labels (list): List of N atom labels (format: "residue_mono_atom").
        view (py3Dmol.view, optional): Existing py3Dmol view object. If None, creates new.
        color (str, optional): Color scheme for the structure.
        bond_color (str, optional): Color for bonds.
        alpha (float, optional): Transparency value (0.0-1.0). Defaults to 1.0.
        show_snfg (bool, optional): Whether to show SNFG symbols. Defaults to True.
        show_labels (bool, optional): Whether to show monosaccharide labels. Defaults to False.
        show_volume (bool, optional): Whether to show volume surface. Defaults to False.
        pos (str, optional): Position identifier ('ref' or other). Defaults to 'ref'.
    Returns:
        None: Modifies the view object in-place.
    """
    import py3Dmol
    if view is None:
        view = py3Dmol.view(width = 800, height = 800)
    # Read PDB file for connectivity information
    pdb_content = Path(pdb_file).read_text() if isinstance(pdb_file, (Path, str)) else df_to_pdb_content(pdb_file[0])
    if pos != 'ref':
        pdb_content = pdb_content.replace(" X ", " B ")
    # Create a new PDB content with updated coordinates
    new_pdb_lines, coord_idx = [], 0
    pdb_lines = pdb_content.split('\n')
    for line in pdb_lines:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            # Skip hydrogen atoms as they're filtered in coords
            if line[12:16].strip()[0] == 'H':
                continue
            # Update coordinates in the PDB line
            new_line = (line[:30] + f"{coords[coord_idx][0]:8.3f}{coords[coord_idx][1]:8.3f}{coords[coord_idx][2]:8.3f}" + line[54:])
            new_pdb_lines.append(new_line)
            coord_idx += 1
        else:
            new_pdb_lines.append(line)
    # Build explicit connectivity so 3Dmol won't draw phantom bonds between clashing rings
    atoms = []
    for line in new_pdb_lines:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            aname = line[12:16].strip()
            atoms.append({'serial': int(line[6:11]), 'name': aname, 'res': (line[21:22], int(line[22:26])),
                          'mono': line[17:20].strip(), 'elem': line[76:78].strip() or aname[0],
                          'coord': np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])})
    cov = {'C': 0.77, 'N': 0.75, 'O': 0.73, 'S': 1.02, 'P': 1.06, 'H': 0.37}
    bonds = defaultdict(set)
    by_res = defaultdict(list)
    for a in atoms:
        by_res[a['res']].append(a)
    for res_atoms in by_res.values():
        for i in range(len(res_atoms)):
            for j in range(i + 1, len(res_atoms)):
                a, b = res_atoms[i], res_atoms[j]
                if np.linalg.norm(a['coord'] - b['coord']) < cov.get(a['elem'], 0.77) + cov.get(b['elem'], 0.77) + 0.45:
                    bonds[a['serial']].add(b['serial'])
                    bonds[b['serial']].add(a['serial'])
    oxygens = [a for a in atoms if a['elem'] == 'O']
    for a in atoms:
        anomeric = 'C2' if a['mono'] in C2_PATTERN.split('|') else 'C1'
        # Besides anomeric carbons, the sulfur, carbon, or phosphorus of a substituent residue (SO3, MEX, ACX, PCX) binds an oxygen of the sugar it sits on
        if a['name'] != anomeric and (a['mono'] not in NON_MONO or a['elem'] == 'O'):
            continue
        best, best_d = None, 1.8
        for o in oxygens:
            if o['res'] == a['res']:
                continue
            d = np.linalg.norm(a['coord'] - o['coord'])
            if d < best_d:
                best, best_d = o, d
        if best is not None:
            bonds[a['serial']].add(best['serial'])
            bonds[best['serial']].add(a['serial'])
    conect_lines = []
    for serial in sorted(bonds):
        partners = sorted(bonds[serial])
        for i in range(0, len(partners), 4):
            conect_lines.append('CONECT' + f'{serial:>5}' + ''.join(f'{p:>5}' for p in partners[i:i + 4]))
    # CONECT records after an END line are silently ignored by 3Dmol, so drop the END tail first
    model_lines = [l for l in new_pdb_lines if not l.startswith('END')]
    # assignBonds=False makes 3Dmol use only these CONECT records, not distance-based perception
    view.addModel('\n'.join(model_lines + conect_lines), "pdb", {'assignBonds': False})
    if show_volume:
        view.addSurface(py3Dmol.VDW, {'opacity': 0.5})
    # Group atoms by monosaccharide
    mono_groups = {}
    for i, (coord, label) in enumerate(zip(coords, labels)):
        if label.split('_')[-1].startswith('H'):
            continue  # Skip hydrogen atoms
        mono_id, mono_name = label.split('_')[:2]
        if mono_id not in mono_groups:
            mono_groups[mono_id] = {'atoms': [], 'center': [], 'name': mono_name}
        atom_name = label.split('_')[-1]
        mono_groups[mono_id]['atoms'].append({
            'coord': coord,
            'name': atom_name,
            'type': atom_name[0],
            'idx': i,
            'full_label': label
        })
    # Add atoms and create bonds for each monosaccharide
    for mono_id, group in mono_groups.items():
        atoms = group['atoms']
        mono_name = group['name']
        is_sialic = mono_name in ['SIA', 'SLB', 'NGC']
        # Create lookup for atoms by name
        atom_lookup = {atom['name']: atom for atom in atoms}
        # Handle ring bonds
        ring_atoms = {'C2', 'C3', 'C4', 'C5', 'C6', 'O6'} if is_sialic else {'C1', 'C2', 'C3', 'C4', 'C5', 'O5'}
        # Add SNFG symbols and labels if requested
        if all(a in atom_lookup for a in ring_atoms):
            center = np.mean([atom_lookup[a]['coord'] for a in ring_atoms], axis = 0)
            mono_groups[mono_id]['center'] = center
            mono_name = map_dict[mono_name][:-2]  # Remove linkage info
            if show_snfg:
                add_snfg_symbol(view, center, mono_name, alpha = alpha)
            if show_labels:
                offset = 1.5 if show_snfg else 1.0
                label_pos = center + np.array([0, 0, offset])
                view.addLabel(mono_name, {
                    'position': {'x': label_pos[0], 'y': label_pos[1], 'z': label_pos[2]},
                    'backgroundColor': bond_color,
                    'fontColor': 'white',
                    'fontSize': 12,
                    'alpha': 0.8
                })
    view.setStyle({'stick': {}})
    if color:
        view.setStyle({'chain': 'B'}, {'stick':{'colorscheme': color}})


@rescue_glycans
def plot_glycan_3D(glycan, filepath = None, stereo = None, view = None, show_volume = False, volume_params = {}, color_by_confidence = False, **plot_kwargs):
    """Creates a 3D visualization of a glycan structure from its IUPAC sequence.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): Stereochemistry specification ('alpha' or 'beta').
                              If None, inferred from sequence.
        filepath (str, optional): Path to PDB file to use.
        view (py3Dmol.view, optional): Existing py3Dmol view object. If None, creates new.
        show_volume (bool, optional): Whether to show volume surface. Defaults to False.
        volume_params (dict, optional): Parameters for volume rendering.
        **plot_kwargs: Additional arguments passed to _do_3d_plotting.
    Returns:
        py3Dmol.view: The configured view object with rendered glycan.
    """
    import py3Dmol
    from IPython.display import display, HTML
    # Create view if not provided
    if view is None:
        view = py3Dmol.view(width = 800, height = 800)
    # Get structure data
    pdb_file = get_example_pdb(glycan, stereo=stereo) if not filepath else filepath
    # Drawn from the atoms extract_3D_coordinates keeps, so that the protein and waters of a complex cannot shift the PDB lines against the coordinates
    pdb_file = pdb_file if isinstance(pdb_file, tuple) else (extract_3D_coordinates(pdb_file),)
    coords_df = pdb_file[0][~pdb_file[0]['atom_name'].str.startswith('H')]
    coords = coords_df[['x', 'y', 'z']].values
    labels = [f"{row['residue_number']}_{row['monosaccharide']}_{row['atom_name']}" for _, row in coords_df.iterrows()]
    if color_by_confidence:
        plot_kwargs['color'] = {'prop': 'b', 'gradient': 'roygb', 'min': 0, 'max': 100}
        plot_kwargs['pos'] = 'mobile'
        # Plot structure
    _do_3d_plotting(pdb_file, coords, labels, view = view, show_volume = show_volume, **plot_kwargs)
    # Set view options
    view.zoomTo()
    view.render()
    if color_by_confidence:
        display(HTML(
            "<div style='width:320px;font-family:sans-serif;font-size:12px'>"
            "<div style='height:14px;border:1px solid #888;"
            "background:linear-gradient(to right,#ff0000,#ff8000,#ffff00,#00c000,#0000ff)'></div>"
            "<div style='display:flex;justify-content:space-between'>"
            "<span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div>"
            "<div style='display:flex;justify-content:space-between'>"
            "<span>low confidence</span><span>high confidence</span></div>"
            "<div style='color:#666'>score = 100·exp(−err/30), err in °</div></div>"))
    return view


def plot_superimposed_glycans(superposition_result, filepath='', animate=True, rotation_speed=1,
                              show_labels=False, show_snfg=True):
    """Creates a 3D visualization of superimposed glycan structures.
    Args:
        superposition_result (dict): Output from superimpose_glycans() function.
        filepath (str, optional): Path to save the visualization image. If empty, no file is saved.
        animate (bool, optional): Whether to animate the visualization. Defaults to True.
        rotation_speed (int, optional): Speed of rotation if animated. Defaults to 1.
        show_labels (bool, optional): Whether to show monosaccharide labels. Defaults to False.
        show_snfg (bool, optional): Whether to show SNFG symbols. Defaults to True.
    Returns:
        py3Dmol.view: The configured view object with rendered superimposed glycans.
    """
    import py3Dmol
    from IPython.display import display, HTML
    view = py3Dmol.view(width=800, height=800)
    # Plot both structures
    _do_3d_plotting(superposition_result['ref_conformer'], superposition_result['ref_coords'], superposition_result['ref_labels'], view=view,
                    alpha=0.85, show_snfg=show_snfg, show_labels=show_labels)
    _do_3d_plotting(superposition_result['mobile_conformer'], superposition_result['transformed_coords'], superposition_result['mobile_labels'], view=view,
                    color='skyblueCarbon', alpha=1.0, show_snfg=show_snfg, show_labels=show_labels, pos="mobile")
    # Add RMSD information
    rmsd = superposition_result['rmsd']
    view.addLabel(f'RMSD: {rmsd:.2f} Å', {
        'position': {'x': superposition_result['ref_coords'][0][0],
                     'y': superposition_result['ref_coords'][0][1],
                     'z': superposition_result['ref_coords'][0][2] + 5},
        'backgroundColor': 'black',
        'fontColor': 'white',
        'fontSize': 14
    })
    # Set view options
    view.zoomTo()
    view.render()
    if filepath:
        capture_html = f"""
        <button onclick="saveImage()" style="padding: 8px 16px; margin: 10px 0;">Save Image</button>
        <div id="debug_output" style="color: #666;"></div>
        <script>
        function log(msg) {{
            console.log(msg);
            document.getElementById('debug_output').textContent = msg;
        }}
        
        function saveImage() {{
            log('Finding canvas...');
            
            // Try different selectors to find the canvas
            let canvas = document.querySelector('.viewer_3Dmoljs canvas') || 
                        document.querySelector('.mol-container canvas') ||
                        document.querySelector('canvas');
                        
            if (!canvas) {{
                log('Error: No canvas found!');
                return;
            }}
            
            log('Canvas found, getting data URL...');
            
            try {{
                let dataURL = canvas.toDataURL('image/png');
                log('Got data URL, creating download...');
                
                let link = document.createElement('a');
                link.download = '{filepath}';
                link.href = dataURL;
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
                
                log('Download triggered!');
            }} catch (error) {{
                log('Error: ' + error.message);
                console.error(error);
            }}
        }}
        </script>
        """
        display(HTML(capture_html))
        print(f"Click the 'Save Image' button above to save the visualization to {filepath}")
    if animate:
        view.spin(True)
    return view


def calculate_average_metric(graph, pattern_in, metric):
    """Calculate average of the specified metric across all nodes in the graph.
    Excludes nodes related to the pattern to ensure fair comparison.
    Args:
      graph: NetworkX DiGraph of glycan structure
      pattern: Pattern to exclude from calculation
      metric: Metric to average
    Returns:
      Average value of metric across non-pattern nodes, or None if none of them carries it
    """
    pattern = pattern_in.replace('[', '').replace(']', '')
    try:
        pattern_nodes = sorted({n for m in subgraph_isomorphism(graph, pattern, return_matches=True)[1] for n in m})
    except Exception:  # bare linkages such as "a2-6" are not motifs, so match them on the node label
        pattern_nodes = [n for n, attrs in graph.nodes(data=True) if attrs.get('string_labels', '') == pattern]
    predecessor_nodes = []
    for pattern_node in pattern_nodes:
        pred = list(graph.predecessors(pattern_node))
        if pred:  # Each node has exactly one predecessor
            pred = list(graph.predecessors(pred[0]))
            if pred:
                predecessor_nodes.append(pred[0])
    exclude_nodes = set(pattern_nodes + predecessor_nodes)
    metric_values = []
    for node, attrs in graph.nodes(data=True):
        if node in exclude_nodes:
            continue
        if metric not in attrs or not isinstance(attrs[metric], (int, float)):
            continue
        metric_values.append(attrs[metric])
    if not metric_values:
        return None
    return sum(metric_values) / len(metric_values)


def find_difference(glycans, pattern=None, alternative=None, metric="SASA", struc_dict=structure_graphs, plot=False, palette=None):
    """Analyze differences in glycan properties between twin pairs based on pattern presence/absence or pattern substitution.
    Args:
      glycans: List of glycan structures to analyze
      pattern: String pattern to analyze (e.g., "[Fuc(a1-6)]") for presence/absence comparison
      alternative: String pattern to compare against the first pattern (e.g., "a2-6" vs "a2-3")
                  When provided, function compares substitution rather than presence/absence
      metric: Property to compare (default: "SASA")
      struc_dict: Dictionary of glycan structure graphs
      plot: Whether to generate and return a visualization, as a viscose figure under the key "plot" (default: False)
      palette: viscose palette (optional; the one chosen with viscose.set_palette, else Aura)
    Returns:
      Dictionary with statistical analysis results
    """
    if struc_dict is None:
        raise ValueError("structure_graphs dictionary must be provided")
    twins = []
    if alternative is None:
        # Case 1: Presence/absence comparison (original functionality)
        if pattern is None:
            raise ValueError("pattern must be provided for presence/absence comparison")
        for g in glycans:
            if pattern in g:
                twin = [t for t in glycans if compare_glycans(t, g.replace(pattern,""))]
                if twin:
                    twins.append((g, twin[0]))
    else:
        # Case 2: Substitution comparison
        if pattern is None:
            raise ValueError("pattern must be provided along with alternative")
        for g in glycans:
            if pattern in g:
                # Create the alternative version by substituting the pattern
                alt_version = g.replace(pattern, alternative)
                # Check if the alternative version exists in the dataset
                twin = [t for t in glycans if compare_glycans(t, alt_version)]
                if twin:
                    twins.append((g, twin[0]))
    # Continue with the original analysis
    with_pattern_values, without_pattern_values, measured = [], [], []
    for with_pat, without_pat in twins:
        graph_with = struc_dict.get(with_pat, '')
        graph_without = struc_dict.get(without_pat, '')
        if not (graph_with and graph_without):
            continue
        with_pat_value = calculate_average_metric(graph_with, pattern, metric)
        without_pat_value = calculate_average_metric(graph_without, pattern if alternative is None else alternative, metric)
        if with_pat_value is None or without_pat_value is None:
            continue
        with_pattern_values.append(with_pat_value)
        without_pattern_values.append(without_pat_value)
        measured.append((with_pat, without_pat))
    if not with_pattern_values:
        return {"pattern": pattern, "alternative": alternative, "metric": metric, "n_pairs": 0, "twins": twins}
    with_pattern_array = np.array(with_pattern_values)
    without_pattern_array = np.array(without_pattern_values)
    differences = with_pattern_array - without_pattern_array
    from scipy import stats
    with np.errstate(divide='ignore', invalid='ignore'):  # one pair leaves no degrees of freedom, so its p-value is NaN
        ttest_result = stats.ttest_rel(with_pattern_array, without_pattern_array)
    effect_size, _ = cohen_d(with_pattern_array, without_pattern_array, paired = True)
    # Create descriptive labels based on the comparison type
    if alternative is None:
        label_with = f'With {pattern}'
        label_without = f'Without {pattern}'
    else:
        label_with = f'With {pattern}'
        label_without = f'With {alternative}'
    results = {
        "pattern": pattern,
        "alternative": alternative,
        "metric": metric,
        "n_pairs": len(with_pattern_values),
        "with_pattern_mean": np.mean(with_pattern_array),
        "without_pattern_mean": np.mean(without_pattern_array),
        "mean_difference": np.mean(differences),
        "median_difference": np.median(differences),
        "std_difference": np.std(differences),
        "ttest_statistic": ttest_result.statistic,
        "ttest_pvalue": ttest_result.pvalue,
        "alpha": (alpha := get_alphaN(len(with_pattern_values))),
        "significant": ttest_result.pvalue < alpha,
        "effect_size": effect_size,
        "raw_with_pattern": with_pattern_array.tolist(),
        "raw_without_pattern": without_pattern_array.tolist(),
        "twins": twins  # Include the identified twin pairs in the results
    }
    if plot:
        fig, ax = vc.subplots(figsize=(10, 6), palette=palette)
        data = {
            label_without: without_pattern_array,
            label_with: with_pattern_array
        }
        ax.boxplot(data, width=0.5, colors=['a3', 'b3'], fliers=False, points=False)
        # Both points of a pair sit at the same offset from their box, so that the line joining them ends on them
        offsets = np.random.default_rng(42).uniform(-0.12, 0.12, size=len(with_pattern_array))
        for i in range(len(with_pattern_array)):
            ax.plot([offsets[i], 1 + offsets[i]], [without_pattern_array[i], with_pattern_array[i]], color='ink', alpha=0.2, lw=0.5)
        for i, (values, names) in enumerate(zip(data.values(), ([w for _, w in measured], [w for w, _ in measured]))):
            ax.scatter(i + offsets, values, alpha=0.7, s=40, color=['a1', 'b1'][i], edge=('white', 0.5), z=5, names=names)
        ax.bracket(0, 1, results["ttest_pvalue"] if results["significant"] else 'n.s.')
        ax.set_ylabel(f'{metric} Value')
        # Update title based on comparison type
        if alternative is None:
            title = f'Comparison of {metric} with and without {pattern}'
        else:
            title = f'Comparison of {metric} between {pattern} and {alternative}'
        fig.suptitle(title, f"{len(measured)} twin pairs · mean {results['without_pattern_mean']:.3f} vs {results['with_pattern_mean']:.3f} · Cohen's d {results['effect_size']:.2f}")
        fig.show(viewer=False)
        results["plot"] = fig
    return results


def extract_torsion_angles(disaccharide: str,
                           structure_graphs: Dict[str, nx.DiGraph] = structure_graphs
                           ) -> Tuple[List[float], List[float]]:
    """Extract phi and psi torsion angles for a specific disaccharide linkage across all glycan structures.
    Args:
      disaccharide: String representing the disaccharide (e.g., "Fuc(a1-2)Gal")
      structure_graphs: Dictionary of glycan structure graphs
    Returns:
      Tuple of (phi_angles, psi_angles) lists
    """
    # Parse the disaccharide pattern
    parts = disaccharide.split("(")
    successor_sugar = parts[0]  # e.g., "Fuc"
    linkage_parts = parts[1].split(")")
    linkage = linkage_parts[0]  # e.g., "a1-2"
    predecessor_sugar = linkage_parts[1]  # e.g., "Gal"
    # Collect torsion angles
    phi_angles, psi_angles = [], []
    # Search through all glycan structures
    for glycan_name, graph in structure_graphs.items():
        # Find all nodes that match the linkage
        for node, attrs in graph.nodes(data=True):
            if attrs.get('string_labels', '') != linkage:
                continue
            # Check if this linkage connects the correct sugars
            successors = list(graph.successors(node))
            predecessors = list(graph.predecessors(node))
            if not successors or not predecessors:
                continue
            successor_node = successors[0]
            predecessor_node = predecessors[0]
            successor_attrs = graph.nodes[successor_node]
            predecessor_attrs = graph.nodes[predecessor_node]
            successor_label = successor_attrs.get('string_labels', '')
            predecessor_label = predecessor_attrs.get('string_labels', '')
            if successor_sugar in (successor_label, get_core(successor_label)) and predecessor_sugar in (predecessor_label, get_core(predecessor_label)):
                # Found a matching disaccharide linkage, extract angles
                phi = attrs.get('phi_angle')
                psi = attrs.get('psi_angle')
                if phi is not None and psi is not None:
                    phi_angles.append(phi)
                    psi_angles.append(psi)
    return phi_angles, psi_angles


def ramachandran_plot(disaccharide: str,
                      structure_graphs: Dict[str, nx.DiGraph] = structure_graphs,
                      density: bool = True,
                      filepath: Optional[str] = None,
                      palette: Optional[str] = None) -> vc.Figure:
    """Generate a Ramachandran plot for a specific disaccharide linkage.
    Args:
      disaccharide: String representing the disaccharide (e.g., "Fuc(a1-2)Gal")
      structure_graphs: Dictionary of glycan structure graphs
      density: Whether to show density contours (default: True)
      filepath: Path to save the figure, as .png, .pdf, .svg, .eps, .tif, or .pptx (optional)
      palette: viscose palette (optional; the one chosen with viscose.set_palette, else Aura)
    Returns:
      viscose figure object
    """
    phi_angles, psi_angles = extract_torsion_angles(disaccharide, structure_graphs=structure_graphs)
    if not phi_angles or not psi_angles:
        raise ValueError(f"No torsion angles found for disaccharide: {disaccharide}")
    fig, ax = vc.subplots(figsize=(8, 8), palette=palette)
    xy = np.vstack([phi_angles, psi_angles])
    # Each angle centered on its circular mean, so that a conformer across ±180° stays whole
    center = np.degrees(np.arctan2(np.sin(np.radians(xy)).mean(axis=1), np.cos(np.radians(xy)).mean(axis=1)))[:, None]
    centered = (xy - center + 180) % 360 - 180
    # Add density contours if requested
    if density and len(phi_angles) > 3 and np.linalg.matrix_rank(np.cov(centered)) == 2:
        from scipy import stats
        # Calculate the point density on the torus, the kernel summed over its periodic images; the densest points end up on top
        kde = stats.gaussian_kde(centered)
        density_at = lambda points: sum(kde((points - center + 180) % 360 - 180 + np.array([[dx], [dy]])) for dx in (-360, 0, 360) for dy in (-360, 0, 360))
        ax.scatter(phi_angles, psi_angles, c=density_at(xy), s=30)
        # 5° steps, which keep the figure's source small
        grid = np.linspace(-180, 180, 73)
        ax.contour(grid, grid, density_at(np.vstack([axis.ravel() for axis in np.meshgrid(grid, grid)])).reshape(len(grid), len(grid)), levels=5, color='ink', lw=0.5, alpha=0.4, z=4)
        ax.colorbar('Density')
    else:
        # Create the scatter plot
        ax.scatter(phi_angles, psi_angles, alpha=0.7, s=30)
    # Set plot limits and labels
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xlabel('Phi (°)')
    ax.set_ylabel('Psi (°)')
    ax.set_title(f'Ramachandran Plot for {disaccharide}')
    # Add grid lines
    ax.grid()
    # Add the origin lines
    ax.axhline(0)
    ax.axvline(0)
    # Add statistics
    phi_rad, psi_rad = np.radians(phi_angles), np.radians(psi_angles)
    phi_r = min(np.hypot(np.mean(np.sin(phi_rad)), np.mean(np.cos(phi_rad))), 1.0)
    psi_r = min(np.hypot(np.mean(np.sin(psi_rad)), np.mean(np.cos(psi_rad))), 1.0)
    stats_text = (
        f"n = {len(phi_angles)}\n"
        f"Mean φ = {np.degrees(np.arctan2(np.mean(np.sin(phi_rad)), np.mean(np.cos(phi_rad)))):.1f}° ± {np.degrees(np.sqrt(-2 * np.log(phi_r))):.1f}°\n"
        f"Mean ψ = {np.degrees(np.arctan2(np.mean(np.sin(psi_rad)), np.mean(np.cos(psi_rad)))):.1f}° ± {np.degrees(np.sqrt(-2 * np.log(psi_r))):.1f}°"
    )
    ax.text(0.05, 0.95, stats_text, axes_fraction=True, va='top', halo=2.6)
    if filepath:
        # Every file carries the figure's source, which viscose leaves out past 64 kB, as the points of a dense linkage pass
        fig.save(filepath, source=True)
    fig.show(viewer=False)
    return fig

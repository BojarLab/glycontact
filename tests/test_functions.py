import pytest
import pandas as pd
import numpy as np
import networkx as nx
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
os.environ['PYTEST_RUNNING'] = '1'

# Import the functions to test
from glycontact.process import *
from glycontact.structure import *

TEST_GLYCAN = "Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc"
TEST_PATH = this_dir = Path(__file__).parent / TEST_GLYCAN
TEST_EXAMPLE = TEST_PATH / "cluster0_alpha.pdb"
TEST_LECTIN_BOUND = this_dir = Path(__file__).parent / "3ZW1.pdb"
TEST_PROTEIN_ATTACHED = this_dir = Path(__file__).parent / "7T6X.pdb"


def test_make_atom_contact_table():
    result = get_contact_tables(TEST_GLYCAN, level='atom', my_path=TEST_PATH)[0]
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]  # Should be square matrix


def test_make_monosaccharide_contact_table():
    result = get_contact_tables(TEST_GLYCAN, level='monosaccharide', my_path=TEST_PATH)[0]
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]  # Should be square matrix


def test_focus_table_on_residue():
    # Create a test table with multiple residue types
    test_table = pd.DataFrame(
        [[0, 1, 2], [3, 0, 4], [5, 6, 0]],
        index=['1_MAN', '2_GLC', '3_GAL'],
        columns=['1_MAN', '2_GLC', '3_GAL']
    )
    result = focus_table_on_residue(test_table, 'MAN')
    assert isinstance(result, pd.DataFrame)
    assert result.shape == (1, 1)
    assert list(result.index) == ['1_MAN']


def test_get_glycoshape_IUPAC():
  result = get_glycoshape_IUPAC(fresh=False)
  assert isinstance(result, set)
  assert len(result) > 0  # Should have at least some glycans
  # Check if some common glycans are in the result
  common_glycans = ["Man(a1-3)Man", "GlcNAc(b1-4)GlcNAc"]
  assert any(glycan in result for glycan in common_glycans)


def test_calculate_torsion_angle():
    # Create a set of 4 coordinates that form a known torsion angle
    coords = [
        [1, 0, 0],
        [0, 0, 0],
        [0, 1, 0],
        [0, 1, 1]
    ]
    result = calculate_torsion_angle(coords)
    assert isinstance(result, float)
    assert result == pytest.approx(-90.0, abs=1e-5)


def test_convert_glycan_to_class():
    test_glycan = "Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)]Man(a1-6)Man"
    result = convert_glycan_to_class(test_glycan)
    assert result == "X[XXNAc]XX"


def test_group_by_silhouette():
    test_glycans = [
        "Man(a1-3)[Gal(b1-4)]Man",
        "Gal(b1-3)[Fuc(a1-4)]GlcNAc",
        "Man(a1-2)Man"
    ]
    result = group_by_silhouette(test_glycans, mode='X')
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3
    # The first two glycans should have the same silhouette
    assert result.iloc[0]['silhouette'] == result.iloc[1]['silhouette']
    # The third glycan should have a different silhouette
    assert result.iloc[0]['silhouette'] != result.iloc[2]['silhouette']


@pytest.fixture(scope="module")
def real_data():
  # Single check for glycan database
  if not TEST_PATH.exists():
    pytest.skip(f"Test glycan {TEST_GLYCAN} not available in database")
  example_pdb = get_example_pdb(TEST_GLYCAN, my_path=TEST_PATH)
  df, interaction_dict = get_annotation(TEST_GLYCAN, example_pdb, threshold=3.5)
  contacts = get_contact_tables(TEST_GLYCAN, my_path=TEST_PATH)
  return {
    'pdb': example_pdb,
    'df': df,
    'interaction_dict': interaction_dict,
    'contact_tables': contacts
  }


def test_monosaccharide_preference_structure(real_data):
  # Create contact table and then run the function
  contact_table = make_monosaccharide_contact_table(real_data['df'], threshold=20, mode='distance')
  result = monosaccharide_preference_structure(contact_table, 'GlcNAc', threshold=2)
  assert isinstance(result, dict)


def test_map_data_to_graph(real_data):
  # Run all the preprocessing functions
  df = real_data['df']
  interaction_dict = real_data['interaction_dict']
  # Run the ring conformation function
  ring_conf = get_ring_conformations(df)
  # Run the torsion angles function
  torsion_angles = get_glycosidic_torsions(df, interaction_dict)
  # Create a computed DataFrame
  residue_ids = df['residue_number'].unique()
  computed_df = pd.DataFrame({
    'Monosaccharide_id': residue_ids,
    'Monosaccharide': [df[df['residue_number'] == r]['monosaccharide'].iloc[0] for r in residue_ids],
    'SASA': [100.0] * len(residue_ids),
    'flexibility': [0.5] * len(residue_ids)
  })
  # Run the function that's being tested
  result = map_data_to_graph(computed_df, interaction_dict, ring_conf, torsion_angles)
  assert isinstance(result, nx.Graph)
  assert len(result.nodes) > 0
  assert len(result.edges) > 0


def test_inter_structure_variability_table(real_data):
    result = inter_structure_variability_table(real_data['contact_tables'], mode='standard')
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]  # Should be square
    # Values should be non-negative
    assert (result.values >= 0).all()


def test_make_correlation_matrix(real_data):
    result = make_correlation_matrix(real_data['contact_tables'])
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]  # Should be square
    # Diagonal elements should be close to 1 (self-correlation)
    assert np.allclose(np.diag(result), 1.0, atol=0.1)


def test_inter_structure_frequency_table(real_data):
    result = inter_structure_frequency_table(real_data['contact_tables'], threshold=10)
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]  # Should be square
    # Values should be integers (counts)
    assert np.all(result.values.astype(int) == result.values)


def test_get_sasa_table():
    result = get_sasa_table(TEST_GLYCAN, my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)
    assert 'SASA' in result.columns
    assert 'Monosaccharide' in result.columns


def test_get_annotation():
    df, interactions = get_annotation(TEST_GLYCAN, get_example_pdb(TEST_GLYCAN, my_path=TEST_PATH), threshold=3.5)
    assert isinstance(df, pd.DataFrame)
    assert isinstance(interactions, dict)


def test_annotation_pipeline():
    dfs, int_dicts = annotation_pipeline(TEST_GLYCAN, my_path=TEST_PATH)
    assert isinstance(dfs, tuple)
    assert isinstance(int_dicts, tuple)


def test_get_all_clusters_frequency():
    result = get_all_clusters_frequency(fresh=False)
    assert isinstance(result, dict)


def test_get_cluster_frequencies_newest_snapshot(tmp_path):
    with patch('glycontact.process.global_path', tmp_path):
        assert get_cluster_frequencies("Gal(b1-4)Glc") == [57.49, 31.04, 4.32, 3.95, 3.2]
        assert get_all_clusters_frequency()["Gal(b1-4)Glc"] == [57.49, 31.04, 4.32, 3.95, 3.2]


def test_get_cluster_frequencies_downloaded_metadata(tmp_path):
    import json
    (tmp_path / "Gal(b1-4)Glc").mkdir()
    (tmp_path / "Gal(b1-4)Glc" / "glycoshape.json").write_text(json.dumps({"archetype": {"clusters": {"Cluster 0": 60.0, "Cluster 1": 40.0}}}))
    with patch('glycontact.process.global_path', tmp_path):
        assert get_cluster_frequencies("Gal(b1-4)Glc") == [60.0, 40.0]
        assert get_all_clusters_frequency()["Gal(b1-4)Glc"] == [60.0, 40.0]


def test_download_from_glycoshape_replaces_clusters(tmp_path):
    import io, json, zipfile
    folder = tmp_path / "Gal(b1-4)Glc"
    folder.mkdir()
    for k in range(4):
        (folder / f"cluster{k}_alpha.pdb").write_text("stale")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.json", json.dumps({"archetype": {"clusters": {"Cluster 0": 70.0, "Cluster 1": 30.0}}}))
        z.writestr("PDB/alpha.pdb", "MODEL        1\nATOM      1  C1  GLC X   2       0.000   0.000   0.000  1.00  0.00           C\nENDMDL\nMODEL        2\nATOM      1  C1  GLC X   2       1.000   0.000   0.000  1.00  0.00           C\nENDMDL\n")
    with patch('glycontact.process.global_path', tmp_path), patch('requests.get', return_value = MagicMock(content = buf.getvalue())):
        download_from_glycoshape("Gal(b1-4)Glc")
        assert sorted(p.name for p in folder.iterdir()) == ["cluster0_alpha.pdb", "cluster1_alpha.pdb", "glycoshape.json"]
        assert get_cluster_frequencies("Gal(b1-4)Glc") == [70.0, 30.0]


def test_glycan_cluster_pattern():
    major, minor = glycan_cluster_pattern(threshold=70, mute=True)
    assert isinstance(major, list)
    assert isinstance(minor, list)


def test_get_structure_graph():
    result = get_structure_graph(TEST_GLYCAN, example_path = TEST_EXAMPLE, sasa_flex_path=TEST_EXAMPLE)
    assert isinstance(result, nx.Graph)
    assert len(result.nodes) > 0
    assert len(result.edges) > 0


def test_get_structure_graph_raises_when_unmappable():
    with patch('glycontact.process.compare_graphs_with_attributes', return_value={}):
        with pytest.raises(ValueError):
            get_structure_graph(TEST_GLYCAN, example_path = TEST_EXAMPLE, sasa_flex_path=TEST_EXAMPLE)


def test_get_annotation_methyl_monosaccharide(tmp_path):
    pdb = tmp_path / "structure_beta.pdb"
    pdb.write_text("\n".join([
        "ATOM      1  CH3 ROH     1      -3.658   5.687  -1.859  1.00  0.00           C",
        "ATOM      2  O   ROH     1      -3.141   5.450  -3.211  1.00  0.00           O",
        "ATOM      3  C1  NAG     2      -2.488   6.612  -3.835  1.00  0.00           C",
        "ATOM      4  O5  NAG     2      -1.200   6.900  -3.300  1.00  0.00           O",
        "END"]))
    res, interactions = get_annotation("GlcNAc1Me", pdb)
    assert set(res['IUPAC']) == {"GlcNAc1Me"}
    assert 'ROH' not in set(res['monosaccharide'])
    assert interactions == {}


def test_mapping_names_sulfated_reducing_methyl():
    df = pd.DataFrame({'Atom': ['3_GAL_C1'], 'Column': ['2_NAG6SO3_O4'], 'Value': [1.4]})
    mapping, _ = create_mapping_dict_and_interactions(df, {'Gal(b1-4)'}, False, False, False, False, reducing_methyl = True)
    assert mapping['2_NAG6SO3'] == 'GlcNAc1Me6S'


def test_c2_pattern_covers_beta_sialic_acid():
    df = pd.DataFrame({'residue_number': [2, 2, 3, 3], 'monosaccharide': ['GAL', 'GAL', 'SLB', 'SLB'], 'atom_name': ['O6', 'C1', 'C2', 'C1'],
                       'x': [0., 9., 1.4, 3.], 'y': [0., 9., 0., 3.], 'z': [0., 9., 0., 3.]})
    assert process_interactions(df).iloc[0]['Atom'] == '3_SLB_C2'


def test_get_ring_conformations(real_data):
    result = get_ring_conformations(real_data['df'])
    assert isinstance(result, pd.DataFrame)
    assert 'residue' in result.columns
    assert 'monosaccharide' in result.columns
    assert 'conformation' in result.columns


def test_get_glycosidic_torsions(real_data):
    result = get_glycosidic_torsions(real_data['df'], real_data['interaction_dict'])
    assert isinstance(result, pd.DataFrame)
    assert 'linkage' in result.columns
    assert 'phi' in result.columns
    assert 'psi' in result.columns
    assert 'anomeric_form' in result.columns
    assert 'position' in result.columns


def test_get_similar_glycans():
    result = get_similar_glycans(TEST_GLYCAN, rmsd_cutoff=3.0, glycan_database=unilectin_data,
                                 pdb_path=TEST_EXAMPLE)
    assert isinstance(result, list)

def test_gsid_conversion():
  result = gsid_conversion("Man(a1-3)Man")
  assert isinstance(result, str)

def test_convert_ID_not_found():
  result = convert_ID("not-a-real-id")
  assert result == "Not Found"

def test_make_monosaccharide_contact_table_both_mode(real_data):
  result = make_monosaccharide_contact_table(real_data['df'], mode='both')
  assert isinstance(result, list)
  assert len(result) == 2
  assert isinstance(result[0], pd.DataFrame)
  assert isinstance(result[1], pd.DataFrame)

def test_df_to_pdb_content(real_data):
  result = df_to_pdb_content(real_data['df'])
  assert isinstance(result, str)
  assert 'ATOM' in result
  assert 'END' in result

def test_extract_functional_groups(real_data):
  result = extract_functional_groups(real_data['df'])
  assert isinstance(result, dict)
  assert 'oh_groups' in result
  assert 'ch_groups' in result

def test_calculate_ring_normals(real_data):
  functional_groups = extract_functional_groups(real_data['df'])
  result = calculate_ring_normals(real_data['df'], functional_groups)
  assert isinstance(result, dict)
  assert 'oh_groups' in result

def test_get_functional_group_analysis():
  result = get_functional_group_analysis(TEST_GLYCAN, my_path=TEST_PATH)
  assert isinstance(result, dict)
  assert 'functional_groups' in result or 'error' in result

def test_group_by_silhouette_class_mode():
  test_glycans = ["Man(a1-3)Man", "Gal(b1-3)GlcNAc", "Fuc(a1-2)Gal"]
  result = group_by_silhouette(test_glycans, mode='class')
  assert isinstance(result, pd.DataFrame)
  assert len(result) == 3

def test_align_point_sets_fast():
  rng = np.random.default_rng(0)
  coords1 = rng.standard_normal((10, 3))
  coords2 = coords1 + 0.1
  transformed, rmsd = align_point_sets(coords1, coords2, fast=True)
  assert transformed.shape == coords1.shape
  assert rmsd >= 0.0

def test_inter_structure_variability_table_amplify(real_data):
  result = inter_structure_variability_table(real_data['contact_tables'], mode='amplify')
  assert isinstance(result, pd.DataFrame)
  assert result.shape[0] == result.shape[1]

def test_inter_structure_torsion_variability():
  result = inter_structure_torsion_variability(TEST_GLYCAN, my_path=TEST_PATH)
  assert isinstance(result, pd.DataFrame)

def test_calculate_torsion_flexibility_per_residue():
  result = calculate_torsion_flexibility_per_residue(TEST_GLYCAN, my_path=TEST_PATH)
  assert isinstance(result, dict)

def test_get_ring_conformations_empty_df():
  result = get_ring_conformations(pd.DataFrame())
  assert isinstance(result, pd.DataFrame)
  assert list(result.columns) == ['residue', 'monosaccharide', 'Q', 'theta', 'phi', 'conformation']

def test_correct_dataframe(real_data):
  df_copy = real_data['df'].copy()
  result = correct_dataframe(df_copy)
  assert isinstance(result, pd.DataFrame)
  assert 'monosaccharide' in result.columns

# ── lwca.py ──────────────────────────────────────────────────────────────────

try:
  import torch
  from glycontact.lwca import LinearWarmupCosineAnnealingLR, linear_warmup_decay
except ImportError:
  torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")


def _make_optimizer(lr=0.1):
  model = torch.nn.Linear(2, 2)
  return torch.optim.SGD(model.parameters(), lr=lr)


def test_linear_warmup_decay_warmup_phase():
  fn = linear_warmup_decay(warmup_steps=10, total_steps=100, cosine=True)
  assert fn(0) == 0.0
  assert fn(5) == pytest.approx(0.5, abs=1e-6)
  assert fn(10) == pytest.approx(1.0, abs=1e-6)


def test_linear_warmup_decay_cosine_phase():
  fn = linear_warmup_decay(warmup_steps=0, total_steps=100, cosine=True)
  assert fn(0) == pytest.approx(1.0, abs=1e-6)
  assert fn(100) == pytest.approx(0.0, abs=1e-5)


def test_linear_warmup_decay_linear_phase():
  fn = linear_warmup_decay(warmup_steps=0, total_steps=100, cosine=False, linear=True)
  assert fn(50) == pytest.approx(0.5, abs=1e-6)
  assert fn(100) == pytest.approx(0.0, abs=1e-6)


def test_linear_warmup_decay_no_decay():
  fn = linear_warmup_decay(warmup_steps=0, total_steps=100, cosine=False, linear=False)
  assert fn(50) == pytest.approx(1.0, abs=1e-6)


def test_linear_warmup_decay_assertion():
  with pytest.raises(AssertionError):
    linear_warmup_decay(warmup_steps=5, total_steps=100, cosine=True, linear=True)


def test_lwca_scheduler_init():
  opt = _make_optimizer()
  sched = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=5, max_epochs=20)
  assert sched.warmup_epochs == 5
  assert sched.max_epochs == 20


def test_lwca_scheduler_warmup_increases_lr():
  opt = _make_optimizer(lr=0.1)
  sched = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=5, max_epochs=20, warmup_start_lr=0.0)
  lrs = []
  for _ in range(5):
    opt.step()
    sched.step()
    lrs.append(opt.param_groups[0]['lr'])
  assert lrs[-1] >= lrs[0]


def test_lwca_scheduler_state_dict_round_trip():
  opt = _make_optimizer()
  sched = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=3, max_epochs=10)
  sd = sched.state_dict()
  assert 'last_epoch' in sd
  assert 'warmup_epochs' in sd
  sched.load_state_dict(sd)
  assert sched.warmup_epochs == 3


def test_lwca_get_last_lr():
  opt = _make_optimizer()
  sched = LinearWarmupCosineAnnealingLR(opt, warmup_epochs=2, max_epochs=10)
  lrs = sched.get_last_lr()
  assert isinstance(lrs, list)
  assert len(lrs) == len(opt.param_groups)


# ── learning.py ──────────────────────────────────────────────────────────────

try:
  from glycontact.learning import node2y, periodic_mse, periodic_rmse, build_baselines, sample_angle
except ImportError:
  node2y = None
needs_learning = pytest.mark.skipif(node2y is None, reason="torch or torch_geometric not installed")


def test_node2y_all_zero_returns_none():
  assert node2y({}) is None
  assert node2y({"phi_angle": 0, "psi_angle": 0, "SASA": 0, "flexibility": 0}) is None


def test_node2y_partial_values():
  result = node2y({"phi_angle": 45.0, "SASA": 0, "psi_angle": 0, "flexibility": 0})
  assert result == [45.0, 0, 0, 0, 0]


def test_node2y_all_values():
  result = node2y({"phi_angle": 10.0, "psi_angle": -20.0, "SASA": 50.0, "flexibility": 0.3})
  assert result == [10.0, -20.0, 50.0, 0.3, 0]


def test_periodic_mse_identical():
  pred = torch.zeros(10, 2)
  phi_loss, psi_loss = periodic_mse(pred, pred)
  assert phi_loss.item() == pytest.approx(0.0, abs=1e-6)
  assert psi_loss.item() == pytest.approx(0.0, abs=1e-6)


def test_periodic_mse_180_offset():
  pred = torch.full((5, 2), 180.0)
  target = torch.full((5, 2), 0.0)
  phi_loss, psi_loss = periodic_mse(pred, target)
  assert phi_loss.item() > 0
  assert psi_loss.item() > 0


def test_periodic_rmse_is_sqrt_of_mse():
  rng = torch.manual_seed(0)
  pred = torch.randn(8, 2) * 90
  target = torch.randn(8, 2) * 90
  phi_mse, psi_mse = periodic_mse(pred, target)
  phi_rmse, psi_rmse = periodic_rmse(pred, target)
  assert phi_rmse.item() == pytest.approx(phi_mse.sqrt().item(), abs=1e-5)
  assert psi_rmse.item() == pytest.approx(psi_mse.sqrt().item(), abs=1e-5)


def _make_nx_graph_with_attrs():
  G = nx.DiGraph()
  G.add_node(0, string_labels="GlcNAc", SASA=80.0, flexibility=0.4)
  G.add_node(1, string_labels="a1-4", phi_angle=45.0, psi_angle=-60.0)
  G.add_node(2, string_labels="Man", SASA=60.0, flexibility=0.2)
  G.add_edge(0, 1)
  G.add_edge(1, 2)
  return G


def test_build_baselines_returns_callables():
  graphs = [_make_nx_graph_with_attrs()]
  phi_fn, psi_fn, sasa_fn, flex_fn = build_baselines(graphs)
  assert callable(phi_fn)
  assert callable(psi_fn)
  assert callable(sasa_fn)
  assert callable(flex_fn)


def test_build_baselines_sasa_lookup():
  graphs = [_make_nx_graph_with_attrs(), _make_nx_graph_with_attrs()]
  _, _, sasa_fn, flex_fn = build_baselines(graphs)
  assert isinstance(sasa_fn("GlcNAc"), float)
  assert isinstance(flex_fn("Man"), float)


def test_build_baselines_default_fallback():
  graphs = [_make_nx_graph_with_attrs()]
  phi_fn, psi_fn, _, _ = build_baselines(graphs)
  result = phi_fn(("GlcNAc", "Man"))
  assert isinstance(result, (int, float, np.floating))


def test_sample_angle_returns_scalar():
  weights = np.array([0.5, 0.5])
  mus = torch.tensor([30.0, -30.0])
  kappas = torch.tensor([2.0, 2.0])
  result = sample_angle(weights, mus, kappas)
  assert isinstance(result.item(), float)
  assert -180.0 <= result.item() <= 180.0


@needs_learning
def test_create_dataset_split_is_shuffled_and_seeded(tmp_path):
  pytest.importorskip("datasail")
  from glycontact.learning import create_dataset
  names = [f"Glc{i:03d}" for i in range(60)]
  for n in names:
    (tmp_path / n).mkdir()
    (tmp_path / n / "cluster0_alpha.pdb").write_text("")
  with patch("glycontact.learning.get_global_path", return_value = tmp_path), \
       patch("glycontact.learning.get_all_clusters_frequency", return_value = {}), \
       patch("glycontact.learning.get_all_structure_graphs", side_effect = lambda iupac, stereo, libr: [(tmp_path / iupac / "cluster0_alpha.pdb", iupac)]), \
       patch("glycontact.learning.graph2pyg", side_effect = lambda graph, weight, iupac, conformer: MagicMock(weight = weight, iupac = iupac)):
    first = create_dataset(fresh = False, splits = [0.8, 0.2], seed = 1)
    again = create_dataset(fresh = False, splits = [0.8, 0.2], seed = 1)
  test = sorted(p.iupac for p, _ in first[1])
  assert test == sorted(p.iupac for p, _ in again[1])
  ranks = [names.index(n) for n in test]
  assert 0 < len(test) < len(names)
  assert max(ranks) - min(ranks) + 1 > len(ranks)


# ── visualize.py ─────────────────────────────────────────────────────────────

import imageio
import viscose as vc
from unittest.mock import patch, MagicMock
from glycontact.visualize import (
  draw_contact_map, make_gif, show_correlations, show_correlation_dendrogram,
  plot_monosaccharide_instability, plot_glycan_score, show_monosaccharide_preference_structure,
  add_snfg_symbol, _do_3d_plotting, plot_glycan_3D, plot_superimposed_glycans,
  calculate_average_metric, find_difference, extract_torsion_angles, ramachandran_plot
)

_MINIMAL_PDB = "\n".join([
  "HETATM    1  C1  MAN X   1       1.000   2.000   3.000  1.00  0.00           C",
  "HETATM    2  C2  MAN X   1       2.000   3.000   4.000  1.00  0.00           C",
  "HETATM    3  C3  MAN X   1       3.000   4.000   5.000  1.00  0.00           C",
  "HETATM    4  C4  MAN X   1       4.000   5.000   6.000  1.00  0.00           C",
  "HETATM    5  C5  MAN X   1       5.000   6.000   7.000  1.00  0.00           C",
  "HETATM    6  O5  MAN X   1       6.000   7.000   8.000  1.00  0.00           O",
  "END",
])
_MAN_COORDS = np.array([[1.,2.,3.],[2.,3.,4.],[3.,4.,5.],[4.,5.,6.],[5.,6.,7.],[6.,7.,8.]])
_MAN_LABELS = ["1_MAN_C1","1_MAN_C2","1_MAN_C3","1_MAN_C4","1_MAN_C5","1_MAN_O5"]


@pytest.fixture
def pdb_tmp(tmp_path):
  p = tmp_path / "test.pdb"
  p.write_text(_MINIMAL_PDB)
  return p


def _twin_graphs():
  def _g(*specs):
    G = nx.DiGraph()
    for i, (lbl, sasa) in enumerate(specs):
      G.add_node(i, string_labels=lbl, Monosaccharide=lbl, SASA=sasa)
    return G
  return {
    "Fuc(a1-6)GlcNAc": _g(("Fuc", 40.), ("GlcNAc", 80.)),
    "GlcNAc":           _g(("GlcNAc", 80.), ("GlcNAc", 60.)),
    "Fuc(a1-6)Man":     _g(("Fuc", 35.), ("Man", 75.)),
    "Man":              _g(("Man", 70.), ("Man", 55.)),
  }


def test_draw_contact_map_return_plot():
  df = pd.DataFrame([[0, 1], [1, 0]], index=['1_MAN', '2_GLC'], columns=['1_MAN', '2_GLC'])
  ax = draw_contact_map(df, return_plot=True)
  assert isinstance(ax.figure, vc.Figure)


def test_draw_contact_map_closest_contacts_are_darkest():
  df = pd.DataFrame([[0., 4.], [4., 0.]], index=['1_MAN', '2_GLC'], columns=['1_MAN', '2_GLC'])
  ax = draw_contact_map(df, return_plot=True)
  cells = next(a for a in ax.artists if a['kind'] == 'heat')['rgb']
  assert cells[0, 0].sum() < cells[0, 1].sum()


def test_draw_contact_map_no_return():
  df = pd.DataFrame([[0, 2], [2, 0]], index=['1_MAN', '2_GLC'], columns=['1_MAN', '2_GLC'])
  result = draw_contact_map(df, return_plot=False)
  assert result is None


def test_draw_contact_map_with_filepath(tmp_path):
  df = pd.DataFrame([[0,1],[1,0]], index=['1_MAN','2_GLC'], columns=['1_MAN','2_GLC'])
  draw_contact_map(df, filepath=str(tmp_path/'map.png'), return_plot=False)
  assert (tmp_path/'map.png').stat().st_size > 0


def test_draw_contact_map_makes_room_for_all_labels():
  labels = [f'{i}_MAN_C1' for i in range(150)]
  ax = draw_contact_map(pd.DataFrame(np.random.default_rng(0).random((150, 150)), index=labels, columns=labels), return_plot=True)
  ax.figure.layout()
  assert ax.rect[2] / 150 >= 5.5 and ax.rect[3] / 150 >= 5.5


def _make_structure_graph_with_sasa():
  G = nx.DiGraph()
  G.add_node(0, string_labels="Fuc", SASA=40.0, flexibility=0.1)
  G.add_node(1, string_labels="a1-2", phi_angle=30.0, psi_angle=-50.0)
  G.add_node(2, string_labels="Gal", SASA=70.0, flexibility=0.3)
  G.add_edge(0, 1)
  G.add_edge(1, 2)
  return G


def test_calculate_average_metric_excludes_pattern():
  G = _make_structure_graph_with_sasa()
  result = calculate_average_metric(G, "Fuc", "SASA")
  assert isinstance(result, float)
  assert result == pytest.approx(70.0, abs=1e-5)


def test_calculate_average_metric_missing_metric():
  G = _make_structure_graph_with_sasa()
  result = calculate_average_metric(G, "Fuc", "nonexistent_metric")
  assert result is None


def test_extract_torsion_angles_returns_lists():
  phi, psi = extract_torsion_angles("Fuc(a1-2)Gal")
  assert isinstance(phi, list)
  assert isinstance(psi, list)
  assert len(phi) == len(psi)


def test_extract_torsion_angles_known_linkage_nonempty():
  phi, psi = extract_torsion_angles("GlcNAc(b1-4)GlcNAc")
  assert len(phi) > 0


def test_ramachandran_plot_returns_figure():
  phi, psi = extract_torsion_angles("GlcNAc(b1-4)GlcNAc")
  if len(phi) < 4:
    pytest.skip("Not enough angle data for ramachandran plot")
  fig = ramachandran_plot("GlcNAc(b1-4)GlcNAc", density=False)
  assert isinstance(fig, vc.Figure)


def test_ramachandran_plot_raises_for_unknown_linkage():
  with pytest.raises(ValueError):
    ramachandran_plot("Zzz(x1-9)Yyy")


def test_ramachandran_plot_with_density():
  phi, psi = extract_torsion_angles("GlcNAc(b1-4)GlcNAc")
  if len(phi) < 4:
    pytest.skip("Insufficient angle data for density plot")
  fig = ramachandran_plot("GlcNAc(b1-4)GlcNAc", density=True)
  assert isinstance(fig, vc.Figure)
  assert any(a['kind'] == 'contour' and a['lines'] for a in fig.axes[0].artists)


def test_ramachandran_plot_angles_on_one_line():
  graphs = {}
  for i in range(5):
    G = nx.DiGraph()
    G.add_node(0, string_labels="Fuc")
    G.add_node(1, string_labels="a1-2", phi_angle=float(i), psi_angle=float(i))
    G.add_node(2, string_labels="Gal")
    G.add_edges_from([(2, 1), (1, 0)])
    graphs[f'glycan{i}'] = G
  assert isinstance(ramachandran_plot("Fuc(a1-2)Gal", structure_graphs=graphs), vc.Figure)


def test_ramachandran_plot_with_filepath(tmp_path):
  phi, psi = extract_torsion_angles("GlcNAc(b1-4)GlcNAc")
  if len(phi) < 4:
    pytest.skip("Insufficient angle data")
  ramachandran_plot("GlcNAc(b1-4)GlcNAc", density=False, filepath=str(tmp_path/'rama.png'))
  assert (tmp_path/'rama.png').stat().st_size > 0


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_make_gif():
  df = pd.DataFrame([[0,1],[1,0]], index=['1_MAN','2_GLC'], columns=['1_MAN','2_GLC'])
  with patch('imageio.mimsave') as mock_save:
    with patch('IPython.display.display'):
      with patch('IPython.display.Image'):
        make_gif('pfx', [df])
  mock_save.assert_called_once()


def test_make_gif_writes_a_frame_per_table_on_one_scale(tmp_path):
  df = pd.DataFrame([[0.,1.],[1.,0.]], index=['1_MAN','2_GLC'], columns=['1_MAN','2_GLC'])
  with patch('IPython.display.display'):
    with patch('IPython.display.Image'):
      with patch('glycontact.visualize.draw_contact_map', wraps=draw_contact_map) as mock_draw:
        make_gif(str(tmp_path/'pfx'), [df, 3 * df])
  assert all(call.kwargs['vmin'] == 0 and call.kwargs['vmax'] == 3 for call in mock_draw.call_args_list)
  frames = imageio.mimread(tmp_path/'pfx_animation.gif')
  assert len(frames) == 2 and frames[0].shape[:2] == frames[1].shape[:2]


def test_make_gif_without_tables(tmp_path):
  make_gif(str(tmp_path/'pfx'), [])
  assert not (tmp_path/'pfx_animation.gif').exists()


def test_show_correlations(tmp_path):
  df = pd.DataFrame([[1.,.5],[.5,1.]], index=['MAN','GLC'], columns=['MAN','GLC'])
  show_correlations(df, filepath=str(tmp_path/'corr.png'))
  assert (tmp_path/'corr.png').stat().st_size > 0


@pytest.mark.filterwarnings("ignore::scipy.cluster.hierarchy.ClusterWarning")
def test_show_correlation_dendrogram(tmp_path):
  df = pd.DataFrame(
    [[0.,.5,.9],[.5,0.,.8],[.9,.8,0.]],
    index=['MAN','GLC','GAL'], columns=['MAN','GLC','GAL']
  )
  result = show_correlation_dendrogram(df, filepath=str(tmp_path/'dendrogram.png'))
  assert isinstance(result, dict)
  assert sorted(mono for monos in result.values() for mono in monos) == ['GAL', 'GLC', 'MAN']
  assert (tmp_path/'dendrogram.png').stat().st_size > 0


def test_plot_monosaccharide_instability_sum():
  mock_df = pd.DataFrame({'1_MAN':[1.,2.],'2_GLC':[.5,1.5]}, index=['c0','c1'])
  with patch('glycontact.visualize.inter_structure_variability_table', return_value=mock_df):
    plot_monosaccharide_instability('Man(a1-2)Man', mode='sum')


def test_plot_monosaccharide_instability_mean_filepath(tmp_path):
  mock_df = pd.DataFrame({'1_MAN':[1.,2.],'2_GLC':[.5,1.5]}, index=['c0','c1'])
  with patch('glycontact.visualize.inter_structure_variability_table', return_value=mock_df):
    plot_monosaccharide_instability('Man(a1-2)Man', mode='mean', filepath=str(tmp_path)+'/')
  assert (tmp_path/'Man(a1-2)Man_instabilities.pdf').stat().st_size > 0


def test_plot_glycan_score_with_score_list():
  mock_draw = MagicMock()
  with patch('glycontact.visualize.canonicalize_iupac', return_value='Man(a1-2)Man'):
    with patch('glycontact.visualize.GlycoDraw', return_value=mock_draw):
      result = plot_glycan_score('Man(a1-2)Man', score_list=[1.,2.,3.])
  assert result == mock_draw


def test_plot_glycan_score_zero_range():
  mock_draw = MagicMock()
  with patch('glycontact.visualize.canonicalize_iupac', return_value='Man(a1-2)Man'):
    with patch('glycontact.visualize.GlycoDraw', return_value=mock_draw):
      result = plot_glycan_score('Man(a1-2)Man', score_list=[5.,5.,5.])
  assert result == mock_draw


def test_plot_glycan_score_from_graph():
  mock_draw = MagicMock()
  with patch('glycontact.visualize.canonicalize_iupac', return_value='Man(a1-2)Man'):
    with patch('glycontact.visualize.get_structure_graph', return_value=MagicMock()):
      with patch('glycontact.visualize.nx.get_node_attributes', return_value={'0':1.,'1':2.}):
        with patch('glycontact.visualize.GlycoDraw', return_value=mock_draw):
          result = plot_glycan_score('Man(a1-2)Man')
  assert result == mock_draw


def test_plot_glycan_score_with_filepath():
  mock_draw = MagicMock()
  with patch('glycontact.visualize.canonicalize_iupac', return_value='Man(a1-2)Man'):
    with patch('glycontact.visualize.GlycoDraw', return_value=mock_draw):
      result = plot_glycan_score('Man(a1-2)Man', score_list=[1.,2.,3.], filepath='/tmp/')
  assert result == mock_draw


def test_show_monosaccharide_preference_structure():
  with patch('glycontact.visualize.monosaccharide_preference_structure',
             return_value={'r1':'A','r2':'B','r3':'A'}):
    show_monosaccharide_preference_structure(MagicMock(), 'GlcNAc', 3.5)


def test_multi_glycan_monosaccharide_preference_structure(tmp_path):
  table = pd.DataFrame([[0.,5.],[5.,0.]], index=['1_Gal','2_Fuc'], columns=['1_Gal','2_Fuc'])
  with patch('glycontact.process.get_contact_tables', return_value=[table]):
    multi_glycan_monosaccharide_preference_structure('Fuc(a1-2)Gal', 'Gal', filepath=str(tmp_path/'pref.png'))
  assert (tmp_path/'pref.png').stat().st_size > 0


def test_add_snfg_sphere_gal():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Gal')
  v.addSphere.assert_called_once()


def test_add_snfg_sphere_glc():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Glc')
  v.addSphere.assert_called_once()


def test_add_snfg_sphere_man():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Man')
  v.addSphere.assert_called_once()


def test_add_snfg_cube_glcnac():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'GlcNAc')
  v.addBox.assert_called_once()


def test_add_snfg_cube_galnac():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'GalNAc')
  v.addBox.assert_called_once()


def test_add_snfg_diamond_neu5ac():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Neu5Ac')
  assert v.addCylinder.call_count == 12


def test_add_snfg_diamond_neu5gc():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Neu5Gc')
  assert v.addCylinder.call_count == 12


def test_add_snfg_cone_fuc():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Fuc')
  v.addArrow.assert_called_once()


def test_add_snfg_cone_rha():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Rha')
  v.addArrow.assert_called_once()


def test_add_snfg_unknown_no_call():
  v = MagicMock()
  add_snfg_symbol(v, np.zeros(3), 'Unknown')
  v.addSphere.assert_not_called()
  v.addBox.assert_not_called()
  v.addArrow.assert_not_called()


def test_do_3d_plotting_basic(pdb_tmp):
  v = MagicMock()
  with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
    _do_3d_plotting(str(pdb_tmp), _MAN_COORDS, _MAN_LABELS, view=v)
  v.addModel.assert_called_once()
  v.setStyle.assert_called()


def test_do_3d_plotting_snfg_and_labels(pdb_tmp):
  v = MagicMock()
  with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
    _do_3d_plotting(str(pdb_tmp), _MAN_COORDS, _MAN_LABELS, view=v, show_snfg=True, show_labels=True)
  v.addLabel.assert_called()


def test_do_3d_plotting_show_volume(pdb_tmp):
  v = MagicMock()
  with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
    _do_3d_plotting(str(pdb_tmp), _MAN_COORDS, _MAN_LABELS, view=v, show_volume=True)
  v.addSurface.assert_called_once()


def test_do_3d_plotting_color_and_mobile(pdb_tmp):
  v = MagicMock()
  with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
    _do_3d_plotting(str(pdb_tmp), _MAN_COORDS, _MAN_LABELS,
                    view=v, color='skyblueCarbon', bond_color='blue', pos='mobile')
  assert v.setStyle.call_count >= 2


def test_do_3d_plotting_creates_view_when_none(pdb_tmp):
  mock_view = MagicMock()
  with patch('py3Dmol.view', return_value=mock_view):
    with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
      _do_3d_plotting(str(pdb_tmp), _MAN_COORDS, _MAN_LABELS, view=None)
  mock_view.addModel.assert_called_once()


def test_do_3d_plotting_df_path(pdb_tmp):
  v = MagicMock()
  with patch('glycontact.visualize.df_to_pdb_content', return_value=_MINIMAL_PDB):
    with patch.dict('glycontact.visualize.map_dict', {'MAN': 'Manb1'}):
      _do_3d_plotting((MagicMock(),), _MAN_COORDS, _MAN_LABELS, view=v)
  v.addModel.assert_called_once()


def test_plot_glycan_3D_basic():
  mock_view = MagicMock()
  mock_df = pd.DataFrame({
    'atom_name':['C1','C2'], 'x':[1.,2.], 'y':[1.,2.], 'z':[1.,2.],
    'residue_number':[1,1], 'monosaccharide':['MAN','MAN']
  })
  with patch('py3Dmol.view', return_value=mock_view):
    with patch('glycontact.visualize.get_example_pdb', return_value='fake.pdb'):
      with patch('glycontact.visualize.extract_3D_coordinates', return_value=mock_df):
        with patch('glycontact.visualize._do_3d_plotting'):
          result = plot_glycan_3D('Man(a1-2)Man')
  assert result == mock_view


def test_plot_glycan_3D_with_filepath(tmp_path):
  mock_view = MagicMock()
  pdb = str(tmp_path / 'g.pdb')
  mock_df = pd.DataFrame({
    'atom_name':['C1'], 'x':[1.], 'y':[1.], 'z':[1.],
    'residue_number':[1], 'monosaccharide':['MAN']
  })
  with patch('py3Dmol.view', return_value=mock_view):
    with patch('glycontact.visualize.extract_3D_coordinates', return_value=mock_df):
      with patch('glycontact.visualize._do_3d_plotting'):
        result = plot_glycan_3D('Man(a1-2)Man', filepath=pdb)
  assert result == mock_view


def test_plot_superimposed_glycans_no_animate(pdb_tmp):
  superpos = {
    'ref_conformer': str(pdb_tmp), 'ref_coords': _MAN_COORDS, 'ref_labels': _MAN_LABELS,
    'mobile_conformer': str(pdb_tmp), 'transformed_coords': _MAN_COORDS, 'mobile_labels': _MAN_LABELS,
    'rmsd': 1.23
  }
  mock_view = MagicMock()
  with patch('py3Dmol.view', return_value=mock_view):
    with patch('glycontact.visualize._do_3d_plotting'):
      result = plot_superimposed_glycans(superpos, animate=False)
  mock_view.addLabel.assert_called_once()
  assert result == mock_view


def test_plot_superimposed_glycans_animate(pdb_tmp):
  superpos = {
    'ref_conformer': str(pdb_tmp), 'ref_coords': _MAN_COORDS, 'ref_labels': _MAN_LABELS,
    'mobile_conformer': str(pdb_tmp), 'transformed_coords': _MAN_COORDS, 'mobile_labels': _MAN_LABELS,
    'rmsd': 0.5
  }
  mock_view = MagicMock()
  with patch('py3Dmol.view', return_value=mock_view):
    with patch('glycontact.visualize._do_3d_plotting'):
      plot_superimposed_glycans(superpos, animate=True)
  mock_view.spin.assert_called_once_with(True)


def test_plot_superimposed_glycans_with_filepath(pdb_tmp):
  superpos = {
    'ref_conformer': str(pdb_tmp), 'ref_coords': _MAN_COORDS, 'ref_labels': _MAN_LABELS,
    'mobile_conformer': str(pdb_tmp), 'transformed_coords': _MAN_COORDS, 'mobile_labels': _MAN_LABELS,
    'rmsd': 0.5
  }
  mock_view = MagicMock()
  with patch('py3Dmol.view', return_value=mock_view):
    with patch('glycontact.visualize._do_3d_plotting'):
      with patch('IPython.display.display'):
        with patch('IPython.display.HTML'):
          result = plot_superimposed_glycans(superpos, filepath='out.png', animate=False)
  assert result == mock_view


def test_calculate_average_metric_predecessor_chain():
  G = nx.DiGraph()
  G.add_node(0, string_labels="Root", SASA=100.)
  G.add_node(1, string_labels="Mid", SASA=90.)
  G.add_node(2, string_labels="Fuc", SASA=40., Monosaccharide="Fuc")
  G.add_node(3, string_labels="Gal", SASA=70.)
  G.add_edge(0, 1)
  G.add_edge(1, 2)
  G.add_edge(2, 3)
  # "Fuc" node has predecessor Mid, which has predecessor Root → Root goes into predecessor_nodes
  result = calculate_average_metric(G, "Fuc", "SASA")
  assert isinstance(result, float)
  # Root (100) and Gal (70) could be included depending on exclude logic
  assert result > 0.


def test_calculate_average_metric_all_excluded_returns_none():
  G = nx.DiGraph()
  G.add_node(0, string_labels="Fuc", SASA=40., Monosaccharide="Fuc")
  result = calculate_average_metric(G, "Fuc", "SASA")
  assert result is None


def test_find_difference_raises_none_struc_dict():
  with pytest.raises(ValueError):
    find_difference([], pattern="X", struc_dict=None)


def test_find_difference_raises_no_pattern():
  with pytest.raises(ValueError):
    find_difference([], struc_dict={})


def test_find_difference_raises_no_pattern_with_alternative():
  with pytest.raises(ValueError):
    find_difference([], alternative="a2-6", struc_dict=None)


def test_find_difference_presence_absence():
  graphs = _twin_graphs()
  with patch('glycontact.visualize.compare_glycans', side_effect=lambda a, b: a == b):
    result = find_difference(list(graphs.keys()), pattern="Fuc(a1-6)", struc_dict=graphs)
  assert result['pattern'] == "Fuc(a1-6)"
  assert result['alternative'] is None
  assert result['n_pairs'] == 2


def test_find_difference_skips_missing_metric():
  graphs = _twin_graphs()
  for _, attrs in graphs["Man"].nodes(data=True):
    del attrs["SASA"]
  with patch('glycontact.visualize.compare_glycans', side_effect=lambda a, b: a == b):
    result = find_difference(list(graphs.keys()), pattern="Fuc(a1-6)", struc_dict=graphs)
  assert result['n_pairs'] == 1
  assert min(result['raw_without_pattern']) > 0
  assert np.isnan(result['ttest_pvalue'])
  assert not result['significant']


def test_find_difference_substitution():
  def _g(sasa_a, sasa_b):
    G = nx.DiGraph()
    G.add_node(0, string_labels="Neu5Ac", Monosaccharide="Neu5Ac", SASA=sasa_a)
    G.add_node(1, string_labels="Gal", Monosaccharide="Gal", SASA=sasa_b)
    return G
  graphs = {
    "Neu5Ac(a2-3)Gal":     _g(50., 70.),
    "Neu5Ac(a2-6)Gal":     _g(55., 65.),
    "Neu5Ac(a2-3)GalNAc":  _g(48., 68.),
    "Neu5Ac(a2-6)GalNAc":  _g(53., 63.),
  }
  with patch('glycontact.visualize.compare_glycans', side_effect=lambda a, b: a == b):
    result = find_difference(list(graphs.keys()), pattern="a2-3", alternative="a2-6",
                             struc_dict=graphs)
  assert result['alternative'] == "a2-6"
  assert result['n_pairs'] == 2


def test_find_difference_with_plot():
  graphs = _twin_graphs()
  with patch('glycontact.visualize.compare_glycans', side_effect=lambda a, b: a == b):
    result = find_difference(list(graphs.keys()), pattern="Fuc(a1-6)",
                             struc_dict=graphs, plot=True)
  assert isinstance(result['plot'], vc.Figure)
  assert result['plot'].to_png(72.0)


def test_processing_lectin_bound():
    glycans = get_glycan_sequences_from_pdb(TEST_LECTIN_BOUND)
    res = get_glycosidic_torsions(glycans[0], TEST_LECTIN_BOUND)
    assert len(res) > 0
    res = compute_merge_SASA_flexibility(glycans[0], my_path = TEST_LECTIN_BOUND)
    assert len(res) > 0


def test_processing_protein_attached():
    glycans = get_glycan_sequences_from_pdb(TEST_PROTEIN_ATTACHED)
    res = get_glycosidic_torsions(glycans[0], TEST_PROTEIN_ATTACHED)
    assert len(res) > 0
    res = compute_merge_SASA_flexibility(glycans[0], my_path = TEST_PROTEIN_ATTACHED)
    assert len(res) > 0

def test_gsid_conversion_by_key():
    key = next(k for k, e in glycoshape_mirror.items() if e.get('iupac'))
    assert gsid_conversion(key) == glycoshape_mirror[key]['iupac']

def test_gsid_conversion_by_ID():
    entry = next(e for e in glycoshape_mirror.values() if e.get('ID') and e.get('iupac'))
    assert gsid_conversion(entry['ID']) == entry['iupac']

def test_convert_ID_by_key():
    key = next(k for k, e in glycoshape_mirror.items() if e.get('iupac'))
    assert convert_ID(key, output_format='iupac') == glycoshape_mirror[key]['iupac']

def test_convert_ID_to_glytoucan():
    entry = next(e for e in glycoshape_mirror.values() if e.get('iupac'))
    result = convert_ID(entry['iupac'], output_format='glytoucan')
    assert result in glycoshape_mirror
    assert glycoshape_mirror[result].get('iupac') == entry['iupac']

def test_convert_ID_value_to_other_format():
    entry = next(e for e in glycoshape_mirror.values() if e.get('iupac') and e.get('ID'))
    result = convert_ID(entry['iupac'], output_format='ID')
    assert isinstance(result, str)
    assert result != "Not Found"

def test_complex_dict_serializer_round_trip(tmp_path):
    df = pd.DataFrame({'a': [1, 2], 'b': [3.0, 4.0]})
    data = {'k': [(df, {'x': 1})]}
    path = str(tmp_path / 'cd.json')
    ComplexDictSerializer.serialize_complex_dict(data, path)
    result = ComplexDictSerializer.deserialize_complex_dict(path)
    out_df, out_d = result['k'][0]
    assert out_d == {'x': 1}
    assert list(out_df.columns) == ['a', 'b']

def test_df_to_pdb_content_four_character_atom_name(tmp_path):
    df = pd.DataFrame({'atom_number': [1], 'atom_name': ['H2N2'], 'monosaccharide': ['GCS'], 'residue_number': [2],
                       'x': [1.], 'y': [2.], 'z': [3.], 'occupancy': [1.], 'temperature_factor': [0.], 'element': ['H']})
    p = tmp_path / "wide.pdb"
    p.write_text(df_to_pdb_content(df))
    result = extract_3D_coordinates(str(p))
    assert result['atom_name'].tolist() == ['H2N2']
    assert result['monosaccharide'].tolist() == ['GCS']

def test_extract_3D_coordinates_blank_chain(tmp_path):
    p = tmp_path / "blank.pdb"
    p.write_text("ATOM      1  C1  MAN     1       1.000   2.000   3.000  1.00  0.00           C")
    result = extract_3D_coordinates(str(p))
    assert result['chain_id'].tolist() == ['']

def test_series_enantiomer():
    from glycontact.process import _series
    assert [_series(n) for n in ('Ara', 'Araf', 'IdoA2S', 'Fuc', 'Gal', 'GlcNAc', 'D-Rha', 'L-Gal')] == ['L', 'L', 'L', 'L', 'D', 'D', 'D', 'L']

def test_extract_3D_coordinates_nmr_model_relabel(tmp_path):
    base = "ATOM      {n}  C1  MAN A   1       {x}.000   2.000   3.000  1.00  0.00           C"
    pdb = "\n".join(["MODEL        1", base.format(n=1, x=1), "ENDMDL",
                     "MODEL        2", base.format(n=2, x=4), "ENDMDL"])
    p = tmp_path / "nmr.pdb"
    p.write_text(pdb)
    result = extract_3D_coordinates(str(p))
    assert len(result) == 2
    assert set(result['chain_id']) == {'A', 'B'}

def test_make_atom_contact_table_exclusive():
    df = pd.DataFrame({'residue_number': [1, 1, 2], 'monosaccharide': ['MAN', 'MAN', 'GLC'],
                       'atom_name': ['C1', 'O5', 'C1'], 'atom_number': [1, 2, 3],
                       'x': [0., 1., 5.], 'y': [0., 0., 0.], 'z': [0., 0., 0.]})
    result = make_atom_contact_table(df, threshold=10, mode='exclusive')
    assert result.iloc[0, 1] == 0
    assert result.iloc[0, 2] == pytest.approx(5.0)

def test_make_monosaccharide_contact_table_binary():
    df = pd.DataFrame({'residue_number': [1, 1, 2], 'monosaccharide': ['MAN', 'MAN', 'GLC'],
                       'atom_name': ['C1', 'O5', 'C1'],
                       'x': [0., 1., 5.], 'y': [0., 0., 0.], 'z': [0., 0., 0.]})
    result = make_monosaccharide_contact_table(df, threshold=10, mode='binary')
    assert set(np.unique(result.values)) <= {0., 1.}

def test_process_interactions_anomeric_carbon_from_geometry():
    df = pd.DataFrame({'residue_number': [1, 1, 2], 'monosaccharide': ['SIA', 'SIA', 'GAL'],
                       'atom_name': ['C1', 'C2', 'O3'], 'x': [0., 3., 4.4], 'y': [0., 0., 0.], 'z': [0., 0., 0.]})
    with patch('glycontact.process.C2_PATTERN', 'ZZZ'):
        result = process_interactions(df)
    assert result.iloc[0]['Atom'] == '1_SIA_C2'

def test_process_interactions_roh_branch():
    df = pd.DataFrame({'residue_number': [1, 2], 'monosaccharide': ['ROH', 'MAN'],
                       'atom_name': ['O1', 'C1'], 'x': [0., 1.5], 'y': [0., 0.], 'z': [0., 0.]})
    result = process_interactions(df)
    assert list(result.columns) == ['Atom', 'Column', 'Value']
    assert result.iloc[0]['Value'] == pytest.approx(1.5)
    assert result.iloc[0]['Column'].endswith('ROH_O1')

def test_inter_structure_variability_table_from_glycan_string():
    result = inter_structure_variability_table(TEST_GLYCAN, my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)

def test_get_binding_pocket_protein():
    glycans = get_glycan_sequences_from_pdb(TEST_LECTIN_BOUND)
    result = get_binding_pocket(glycans[0], TEST_LECTIN_BOUND, cutoff=4.0)
    assert isinstance(result, pd.DataFrame)

def test_get_binding_pocket_closest_only_with_filepath(tmp_path):
    glycans = get_glycan_sequences_from_pdb(TEST_LECTIN_BOUND)
    out = str(tmp_path / 'pocket.pdb')
    result = get_binding_pocket(glycans[0], TEST_LECTIN_BOUND, all_atoms=False, filepath=out)
    assert isinstance(result, pd.DataFrame)

def test_get_glycan_shielding_protein():
    glycans = get_glycan_sequences_from_pdb(TEST_PROTEIN_ATTACHED)
    result = get_glycan_shielding(glycans[0], TEST_PROTEIN_ATTACHED)
    assert isinstance(result, pd.DataFrame)

def test_inter_structure_variability_table_weighted():
    result = inter_structure_variability_table(TEST_GLYCAN, mode='weighted', my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)


def test_inter_structure_torsion_variability_weighted():
    result = inter_structure_torsion_variability(TEST_GLYCAN, mode='weighted', my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)


def test_inter_structure_torsion_variability_amplify():
    result = inter_structure_torsion_variability(TEST_GLYCAN, mode='amplify', my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)


def test_make_correlation_matrix_from_glycan_string():
    result = make_correlation_matrix(TEST_GLYCAN, my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]


def test_inter_structure_frequency_table_from_glycan_string():
    result = inter_structure_frequency_table(TEST_GLYCAN, my_path=TEST_PATH)
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] == result.shape[1]


def _preference_table():
    labels = ['1_GlcNAc(b1-4)', '2_Man(a1-3)', '3_Gal(b1-4)']
    vals = [[0., 5., 8.], [5., 0., 6.], [8., 6., 0.]]
    return pd.DataFrame(vals, index=labels, columns=labels)


def test_monosaccharide_preference_structure_monolink():
    result = monosaccharide_preference_structure(_preference_table(), 'GlcNAc', 3, mode='monolink')
    assert result == {'1_GlcNAc(b1-4)': 'Man(a1-3)'}


def test_monosaccharide_preference_structure_monosaccharide():
    result = monosaccharide_preference_structure(_preference_table(), 'GlcNAc', 3, mode='monosaccharide')
    assert result == {'1_GlcNAc(b1-4)': 'Man'}


def test_monosaccharide_preference_structure_full_linkage_key():
    result = monosaccharide_preference_structure(_preference_table(), 'Man(a1-3)', 3, mode='default')
    assert result.get('2_Man(a1-3)') == '1_GlcNAc(b1-4)'


def test_glycan_cluster_pattern_prints(capsys):
    major, minor = glycan_cluster_pattern(threshold=70)
    out = capsys.readouterr().out
    assert 'major cluster' in out
    assert isinstance(major, list)
    assert isinstance(minor, list)


def test_get_annotation_tuple_passthrough():
    payload = (pd.DataFrame({'a': [1]}), {'x': [1]})
    assert get_annotation('Man(a1-2)Man', payload) is payload


def test_align_point_sets_nelder_mead():
    rng = np.random.default_rng(2)
    c1 = rng.standard_normal((8, 3))
    c2 = c1 + 0.05
    transformed, rmsd = align_point_sets(c1, c2, fast=False)
    assert transformed.shape == c1.shape
    assert rmsd >= 0.0


def test_superimpose_glycans_self():
    result = superimpose_glycans(str(TEST_EXAMPLE), str(TEST_EXAMPLE), fast=True)
    assert 'rmsd' in result
    assert result['rmsd'] == pytest.approx(0.0, abs=1e-6)
    assert 'transformed_coords' in result


def test_get_binding_pocket_specific_monosaccharide():
    glycans = get_glycan_sequences_from_pdb(TEST_LECTIN_BOUND)
    result = get_binding_pocket(glycans[0], TEST_LECTIN_BOUND, binding_monosaccharide='NAG', cutoff=4.0)
    assert isinstance(result, pd.DataFrame)


def test_get_glycan_shielding_all_chains():
    glycans = get_glycan_sequences_from_pdb(TEST_PROTEIN_ATTACHED)
    result = get_glycan_shielding(glycans[0], TEST_PROTEIN_ATTACHED, same_chain_only=False)
    assert isinstance(result, pd.DataFrame)


def test_linkage_atoms_furanose():
    from glycontact.process import _linkage_atoms
    xyz = {(2, 'C1'): np.array([0.0, 0.0, 0.0]), (2, 'C2'): np.array([-0.5, -1.4, 0.1]), (2, 'O4'): np.array([-0.5, 1.33, 0.0]),
           (2, 'C4'): np.array([-1.9, 1.5, 0.2]), (2, 'O5'): np.array([-3.0, 0.5, 1.0]), (3, 'O3'): np.array([1.43, 0.0, 0.1])}
    assert _linkage_atoms(xyz, 2, 3, 3) == ('O4', 'C1')
    assert _linkage_atoms(xyz, 2, 3, 4) == (None, None)


@needs_torch
def test_build_coordinates_round_trip(tmp_path):
    from glycontact.builder import compile_glycan, build_coordinates, coordinates_to_df, find_clashes
    plan = compile_glycan("Gal(b1-4)GlcNAc6S(b1-6)Gal1Me")
    assert plan['residues'][0]['aglycone'] == 'OMe'
    assert 'SO3' in plan['resname']
    torsions = torch.tensor([[[-70.0, 120.0, -60.0], [-70.0, 180.0, 60.0]]], dtype = torch.float64).deg2rad()
    xyz = build_coordinates(plan, torsions)
    assert xyz.shape == (1, len(plan['atom_name']), 3)
    pdb = tmp_path / "built.pdb"
    pdb.write_text(df_to_pdb_content(coordinates_to_df(plan, xyz[0])))
    measured = get_glycosidic_torsions(plan['glycan'], str(pdb))
    assert len(measured) == 2
    expected = {6: (-70.0, 120.0), 4: (-70.0, 180.0)}
    for _, row in measured.iterrows():
        assert abs((row['phi'] - expected[row['position']][0] + 180) % 360 - 180) < 0.5
        assert abs((row['psi'] - expected[row['position']][1] + 180) % 360 - 180) < 0.5
    counts, closest = find_clashes(plan, xyz)
    assert counts.shape == (1,) and closest.item() > 0


@needs_torch
def test_choose_rotamers():
    from glycontact.builder import compile_glycan, build_coordinates, find_clashes, choose_rotamers
    plan = compile_glycan("Neu5Gc(a2-3)Gal(b1-4)Xyl(b1-4)Xyl(b1-4)Glc")
    torch.manual_seed(0)
    torsions = torch.rand(32, len(plan['links']), 3, dtype = torch.float64) * 2 * np.pi - np.pi
    default = plan['tensors']['pendant_default'].expand(32, -1)
    before = find_clashes(plan, build_coordinates(plan, torsions))[0]
    pendants, puckers = choose_rotamers(plan, torsions)
    after = find_clashes(plan, build_coordinates(plan, torsions, pendants, puckers))[0]
    assert pendants.shape == default.shape and puckers.shape == (32, len(plan['residues']))
    assert (after <= before).all() and after.sum() < before.sum() and (puckers != 0).any()
    assert torch.equal(pendants[before == 0], default[before == 0]) and not puckers[before == 0].any()


@needs_torch
def test_get_neighbor_pairs_flags_14():
    from glycontact.builder import compile_glycan, get_neighbor_pairs
    plan = compile_glycan("Gal(b1-4)Glc")
    g = nx.Graph(plan['bonds'])
    pairs = get_neighbor_pairs(plan, exclude = 2)
    sep = [nx.shortest_path_length(g, i, j) for i, j in zip(pairs['i'].tolist(), pairs['j'].tolist())]
    assert min(sep) == 3 and pairs['is_14'].tolist() == [s == 3 for s in sep] and not all(pairs['is_14'].tolist())


@needs_torch
def test_build_coordinates_flexible():
    from glycontact.builder import compile_glycan, build_coordinates
    rigid, plan = compile_glycan("Neu5Ac(a2-6)Gal(b1-4)GlcNAc"), compile_glycan("Neu5Ac(a2-6)Gal(b1-4)GlcNAc", flexible = True)
    atoms, rigid_atoms = [list(zip(p['residue_number'], p['atom_name'])) for p in (plan, rigid)]
    assert {'hydroxyl', 'amide'} <= {p['kind'] for p in plan['pendants']}
    torch.manual_seed(0)
    torsions = torch.rand(8, len(plan['links']), 3, dtype = torch.float64) * 2 * np.pi - np.pi
    straight = build_coordinates(plan, torsions)
    assert torch.allclose(straight[:, [atoms.index(a) for a in rigid_atoms]], build_coordinates(rigid, torsions), atol = 1e-8)
    bent = build_coordinates(plan, torch.cat([torsions, torch.tensor([0.05, -0.03, 0.04, 0.0]).double().expand(8, len(plan['links']), 4)], -1))
    def angle(xyz, *trio):
        a, b, c = [xyz[:, atoms.index(t)] for t in trio]
        return torch.acos(torch.nn.functional.cosine_similarity(a - b, c - b, dim = -1))
    for trio, bend in (([(3, 'C1'), (2, 'O4'), (2, 'C4')], 0.05), ([(3, 'O5'), (3, 'C1'), (2, 'O4')], -0.03), ([(2, 'C5'), (2, 'C4'), (2, 'O4')], 0.04)):
        assert torch.allclose(angle(bent, *trio) - angle(straight, *trio), torch.full((8,), bend, dtype = torch.float64), atol = 1e-6)


@needs_torch
def test_fragment_library_hydroxyls():
    from glycontact.builder import get_fragment_library
    bare = []
    for f in get_fragment_library()['fragments'].values():
        for o in [a for a, e in zip(f['atoms'], f['elements']) if e == 'O']:
            near = [x for b in f['bonds'] if o in b for x in b if x != o]
            if len(near) == 1 and near[0] in f['ring']:
                bare.append((f['iupac'], o))
    assert not bare


@needs_torch
def test_inherit_joints():
    from glycontact.builder import _inherit_joints
    ring = ['C2', 'C3', 'C4', 'C5', 'C6', 'O6']
    mined = {'iupac': 'Neu5Ac(a', 'n': 9, 'ring': ring, 'joints': [{'atoms': ['O8', 'C8', 'C9', 'O9'], 'value': 66.4, 'linked': {'O8': [69.3, 4]}, 'shares': {'': [[70.3, 7], [-68.8, 2]]}}]}
    other = {'iupac': 'Neu5Ac(b', 'n': 5, 'ring': ring, 'joints': [{'atoms': ['O8', 'C8', 'C9', 'O9'], 'value': 1.0, 'linked': {}, 'shares': {}}]}
    made = {'iupac': 'Neu5Ac9NAc(a', 'n': 0, 'ring': ring, 'joints': [{'atoms': ['O8', 'C8', 'C9', 'N9'], 'value': -92.3, 'linked': {}}, {'atoms': ['C4', 'C5', 'N5', 'C10'], 'value': 120.0, 'linked': {}}]}
    _inherit_joints(made, {'fragments': {'SIA': mined, 'SLB': other, 'NEA': made}})
    assert made['joints'][0] == {'atoms': ['O8', 'C8', 'C9', 'N9'], **{k: mined['joints'][0][k] for k in ('value', 'linked', 'shares')}}
    assert made['joints'][0]['shares'] is not mined['joints'][0]['shares'] and made['joints'][1] == {'atoms': ['C4', 'C5', 'N5', 'C10'], 'value': 120.0, 'linked': {}}


@needs_torch
def test_apply_crystal_shares_glycerol(tmp_path):
    from glycontact.builder import apply_crystal_shares, get_fragment_library
    rows = [{'iupac': 'Neu5Ac(a2-3)', 'glycan': 'Neu5Ac(a2-3)Gal', 'node': 0, 'omega': np.nan, 'o6_linked': False, 'glyc_omega6': -60.0, 'glyc_omega7': 180.0, 'glyc_omega8': 60.0, 'rscc': 0.9, 'occupancy': 1.0, 'altloc': False} for _ in range(30)]
    rows += [{**rows[0], 'glycan': 'Neu5Ac(a2-8)Neu5Ac(a2-3)Gal', 'node': 2, 'glyc_omega7': 60.0} for _ in range(5)]
    pd.DataFrame(rows).to_csv(tmp_path / 'table.tsv', sep = '\t', index = False)
    before = {f['iupac']: f['joints'] for f in get_fragment_library()['fragments'].values()}
    lib, moved = apply_crystal_shares(tmp_path / 'table.tsv', out = tmp_path / 'library.json')
    after = {f['iupac']: f['joints'] for f in get_fragment_library(tmp_path / 'library.json')['fragments'].values()}
    old, new = [{tuple(j['atoms']): j for j in side['Neu5Ac(a']} for side in (before, after)]
    for bond in (('O6', 'C6', 'C7', 'O7'), ('O7', 'C7', 'C8', 'O8'), ('O8', 'C8', 'C9', 'O9')):
        assert len(new[bond]['shares']['']) == 1 and new[bond]['shares'][''][0][1] == 30
        assert {k: v for k, v in new[bond]['shares'].items() if k} == {k: v for k, v in old[bond]['shares'].items() if k}
    assert abs(abs(new[('O7', 'C7', 'C8', 'O8')]['shares'][''][0][0]) - 180) < 15
    assert {tuple(j['atoms'][:3]): j['shares'] for j in after['Neu5Ac9NAc(a']}[('O7', 'C7', 'C8')] == new[('O7', 'C7', 'C8', 'O8')]['shares']
    assert sum(name == 'Neu5Ac(a' for name, _ in moved) == 3


def test_calculate_hydrodynamic_radii():
    assert calculate_hydrodynamic_radii(np.array([[1.0, 2.0, 3.0]]), np.array([10.0])) == pytest.approx((10, 10, 10), rel = 0.025)
    rh, rr, rv = calculate_hydrodynamic_radii(np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]), np.array([10.0, 10.0]))
    assert rh == pytest.approx(13.92, rel = 0.02)  # two touching spheres: friction 1.29 along their axis and 1.449 across it, averaged over orientations as the reciprocals
    assert rv == pytest.approx(10 * (2 * 3.45 / 2.5) ** (1 / 3), rel = 0.02)  # and an intrinsic viscosity of 3.45 where one sphere has Einstein's 2.5
    assert rh < rr


def test_get_hydrodynamic_radii():
    result = get_hydrodynamic_radii(TEST_GLYCAN, my_path = TEST_PATH)
    assert 5 < result['Rh'] < 8 and 5 < result['Rr'] < 9 and result['Rv'] > result['Rh']
    assert result['D'] == pytest.approx(1.380649e-23 * 298.15 / (6 * np.pi * 0.8913e-3 * result['Rh'] * 1e-10) * 1e10, rel = 1e-3)
    assert get_hydrodynamic_radii(TEST_GLYCAN, my_path = TEST_PATH, temperature = 278.15, d2o = 1.0)['D'] < 0.5 * result['D']


def test_ring_pucker_ketopyranose():
    ring = {'O6': (1.247, 0.720, 0.250), 'C2': (0.0, 1.440, -0.250), 'C3': (-1.247, 0.720, 0.250), 'C4': (-1.247, -0.720, -0.250), 'C5': (0.0, -1.440, 0.250), 'C6': (1.247, -0.720, -0.250)}
    atoms = {**ring, 'C1': (0.0, 2.9, 0.2), 'O5': (0.0, -1.5, 1.7)}
    df = pd.DataFrame([{'residue_number': 1, 'monosaccharide': 'BDF', 'IUPAC': 'Fru', 'atom_name': k, 'x': v[0], 'y': v[1], 'z': v[2]} for k, v in atoms.items()])
    assert calculate_ring_pucker(df, 1)['conformation'] in ('2C5', '5C2')
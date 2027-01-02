import pandas as pd
import numpy as np
import viscose as vc
import networkx as nx
import re
import os
import datetime
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
import json
# requests loads in the functions that download, as it costs half a second of import glycontact
import shutil
import pickle
import zipfile
from random import Random
from io import StringIO
from tqdm import tqdm
from pathlib import Path
from typing import Dict, List
from glycowork.glycan_data.loader import DataFrameSerializer, GlycoDataFrame, resolve_motif_name, Sia, lib
from glycowork.glycan_data.stats import hsic
from glycowork.motif.graph import glycan_to_nxGraph, glycan_to_graph, compare_glycans, subgraph_isomorphism, get_possible_topologies
from glycowork.motif.annotate import get_k_saccharides
from glycowork.motif.processing import canonicalize_iupac, rescue_glycans, min_process_glycans, max_specify_glycan, in_lib, PDB_TO_IUPAC as map_dict
from glycowork.motif.regex import preprocess_pattern, compile_component, trace_matches
from glycowork.motif.smiles import glycan_to_smiles
from glycowork.motif.tokenization import stemify_glycan, map_to_basic
from scipy.spatial.distance import cdist

# Aura unless the user chose another palette with viscose.set_palette, before or after importing this
vc.default_palette('aura')
NON_MONO = {'SO3', 'ACX', 'MEX', 'PCX'}
BETA = {'GlcNAc', 'Glc', 'Xyl'}
_UNITED_RADII = {'C': 1.90, 'N': 1.70, 'O': 1.55, 'P': 1.90, 'S': 1.90}  # Angstrom, heavy atoms with their hydrogens folded in
_ATOMIC_MASS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'P': 30.974, 'S': 32.06}  # g/mol
C2_PATTERN = 'NGC|SIA|SLB|NGE|4CD|0CU|1CU|1CD|FRU|5N6|PKM|0KN|0bA|0JA|0PD|KDO|0KO|0CD|0PU|0bB|0JB|0SB|8SB'
CUSTOM_PDB = {k: map_dict[k].split('(')[0] for k in map_dict if any(mod in k for mod in NON_MONO)}
_C1_REDUCING = ['GlcNAc', 'GalNAc', 'Glc', 'Rha', 'Man', 'Gal', 'Fuc', 'Xyl', 'GlcA', 'GlcNS', 'GlcNAc6S', 'Alt',
                'GlcNS6S', 'GlcNS3S6S', 'L-Gul', 'IdoA', '2-4-diacetimido-2-4-6-trideoxyhexose', 'D-Araf',
                'GlcA2S', 'Ara', 'Araf', 'ManNAc', 'GalA', 'GalNAc6S', 'Qui', 'Lyx', 'Ribf', 'L-Tal', 'D-All', 'Glc6S']
_C2_REDUCING = ['Neu5Ac', 'Fru', 'Fruf', 'Neu5Gc', 'Kdn', 'Sor', 'Tag', 'Psif', 'Kdo']
# Every other residue PDB_TO_IUPAC names can end a glycan as well, such as Rha2Ac, Rha2Me, or QuiNAc4NAc
_C1_REDUCING += sorted({v.split('(')[0] for v in map_dict.values() if v.strip() and not v.startswith(tuple(_C2_REDUCING))} - set(_C1_REDUCING))

this_dir = Path(__file__).parent

original_path = Path(os.getenv('GLYCONTACT_DATA_PATH')) if os.getenv('GLYCONTACT_DATA_PATH') else this_dir / 'glycans_pdb'
fallback_path = this_dir / 'GlycoShape.zip'
json_path = this_dir / "20260929_GLYCOSHAPE.json"
with open(json_path) as f:
    glycoshape_mirror = json.load(f)
# Newest GlycoShape snapshot first (the older one has string fields or components_search), entries without clusters last
_mirror_newest_first = sorted(glycoshape_mirror.items(), key = lambda item: (not item[1]["clusters"], isinstance(item[1].get("length"), str) or "components_search" in item[1]))


def _default_stereo(glycan, stereo):
    if stereo is None and isinstance(glycan, str):
        return 'beta' if any(glycan.endswith(mono) for mono in BETA) else 'alpha'
    return stereo


def gsid_conversion(glycan) :
    """ Convert an input glycan from glytoucan ID, glycoshape ID or IUPAC format into the iupac format.
    Args:
    glycan (str): glycan sequence in iupac format, glytoucan ID or glycoshape ID
    Returns:
    String of the converted input glycan in the iupac format
    """
    for key, entry in glycoshape_mirror.items():
        if key == glycan :
            return entry.get('iupac', None)
        if entry.get('ID') == glycan :
            return entry.get('iupac', None)
    return glycan


def fetch_and_convert_pdbs(base_output = "glycontact/glycans_pdb"):
    """Fetches all existing GlyToucan IDs from glycoshape.org and downloads their PDB files.
    Each file is renamed and stored in a folder corresponding to its IUPAC name:
        glycontact/glycans_pdb/{IUPAC}/{IUPAC}.pdb
    Args:
    base_output (str): path where PDB files are stored.
    """
    import requests
    # Step 1: Get all GlyToucan IDs
    available_url = "https://glycoshape.org/api/available"
    print(f"Fetching available GlyToucan IDs from {available_url}...")
    response = requests.get(available_url)
    response.raise_for_status()
    ids = response.json()
    print(f"Found {len(ids)} available IDs.")
    base_pdb_url = "https://glycoshape.org/api/pdb/"
    # Step 2: Download each PDB
    for gly_id in ids:
        try:
            pdb_url = f"{base_pdb_url}{gly_id}"
            pdb_response = requests.get(pdb_url)
            pdb_response.raise_for_status()
            # Step 3: Convert ID → IUPAC
            iupac_name = gsid_conversion(gly_id)
            if not iupac_name:
                print(f"Could not convert {gly_id}, skipping.")
                continue
            # Step 4: Sanitize folder/file name
            safe_name = "".join(c if c.isalnum() or c in "-_()" else "_" for c in iupac_name)
            # Step 5: Create output path
            output_dir = Path(base_output) / safe_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{safe_name}.pdb"
            # Step 6: Save file
            with open(output_path, "wb") as f:
                f.write(pdb_response.content)
        except Exception as e:
            print(f"Failed to process {gly_id}: {e}")


def process_glycoshape(fallback_path):
    # Get the directory where the zip file is located
    base_dir = Path(fallback_path).parent
    # Create GlycoShape folder first
    glycoshape_dir = base_dir / "GlycoShape"
    glycoshape_dir.mkdir(exist_ok=True)
    # Extract main GlycoShape.zip into the GlycoShape folder
    with zipfile.ZipFile(fallback_path, 'r') as zip_ref:
        zip_ref.extractall(glycoshape_dir)
    # Remove original GlycoShape.zip
    Path(fallback_path).unlink()
    # Change working directory to GlycoShape folder
    original_cwd = os.getcwd()
    os.chdir(glycoshape_dir)
    try:
        # Get list of zip files first for tqdm
        zip_files = list(Path(".").glob("*.zip"))
        # Process all zip files within the GlycoShape folder
        for zip_file in tqdm(zip_files, desc = "Processing glycan structures"):
            # Get canonical glycan name for folder
            glycan_name = gsid_conversion(zip_file.stem)
            try:
                canonical_name = canonicalize_iupac(glycan_name)
            except ValueError:
                canonical_name = glycan_name
            glycan_folder = Path(canonical_name)
            glycan_folder.mkdir(exist_ok = True)
            # Extract individual zip file into its own folder
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(glycan_folder)
            # Remove the zip file after extraction
            zip_file.unlink()
        # Process all extracted glycan folders
        for item in Path(".").iterdir():
            if not item.is_dir():
                continue
            glycan_folder = item
            # Find PDB_format_ATOM subfolder
            pdb_atom_path = None
            for root, dirs, files in os.walk(glycan_folder):
                if "PDB_format_ATOM" in dirs:
                    pdb_atom_path = Path(root) / "PDB_format_ATOM"
                    break
            if pdb_atom_path and pdb_atom_path.exists():
                # Move all files from PDB_format_ATOM to glycan folder
                for file in pdb_atom_path.iterdir():
                    if file.is_file():
                        shutil.move(str(file), str(glycan_folder / file.name))
                # Remove everything except moved PDB files
                for item in glycan_folder.iterdir():
                    if item.is_dir():
                        shutil.rmtree(item)
                    elif not item.suffix.lower() in ['.pdb']:
                        item.unlink()
                # Rename files to remove .PDB part
                for file in glycan_folder.iterdir():
                    if ".PDB." in file.name:
                        new_name = file.name.replace(".PDB.", ".")
                        file.rename(glycan_folder / new_name)
    finally:
        # Change back to original directory
        os.chdir(original_cwd)
    # Rename GlycoShape folder to glycans_pdb
    glycoshape_dir.rename(base_dir / "glycans_pdb")


def get_global_path():
    if original_path.exists():
        return original_path
    elif fallback_path.exists():
        print("Identified zipped GlycoShape structures. Starting extraction.")
        process_glycoshape(fallback_path)
        if original_path.exists() and any(original_path.iterdir()):
            print("Extraction succeeded. You should be good to go.")
            return original_path
        else:
            raise FileNotFoundError("Extraction of GlycoShape structures failed. If you followed all the steps described on https://github.com/BojarLab/glycontact, feel free to open an issue.")
    else:
        parent_zip_path = this_dir.parent / 'GlycoShape.zip'
        if parent_zip_path.exists():
            shutil.move(str(parent_zip_path), str(fallback_path))
            print("Found GlycoShape.zip one folder above. Moved to expected location.")
            print("Identified zipped GlycoShape structures. Starting extraction.")
            process_glycoshape(fallback_path)
            if original_path.exists() and any(original_path.iterdir()):
                print("Extraction succeeded. You should be good to go.")
                return original_path
            else:
                raise FileNotFoundError("Extraction of GlycoShape structures failed. If you followed all the steps described on https://github.com/BojarLab/glycontact, feel free to open an issue.")
        else:
            original_path.mkdir(parents = True, exist_ok = True)
            return original_path


if os.getenv('PYTEST_RUNNING') or os.getenv('SKIP_GLYCOSHAPE_CHECK'):
    global_path = Path('dummy_glycoshape_path')
else:
    global_path = None

with open(this_dir / "glycan_graphs.pkl", "rb") as file:
    structure_graphs = pickle.load(file)


class ComplexDictSerializer(DataFrameSerializer):
    """Extends DataFrameSerializer with methods to handle complex defaultdict structures."""

    @classmethod
    def serialize_complex_dict(cls, data_dict: defaultdict, path: str) -> None:
        """Serialize a defaultdict of (DataFrame, dict) tuples to a single JSON file"""
        # Convert defaultdict to a serializable structure
        serialized_dict = {}
        for key, tuple_list in data_dict.items():
            serialized_dict[str(key)] = []
            for df, d in tuple_list:
                # Serialize DataFrame to a dict
                serialized_df = {
                    'columns': list(df.columns),
                    'index': list(df.index),
                    'data': [[cls._serialize_cell(val) for val in row] for _, row in df.iterrows()],
                    'dtypes': {col: str(df[col].dtype) for col in df.columns}
                }
                serialized_dict[str(key)].append((serialized_df, d))
        # Write to file
        with open(path, 'w') as f:
            json.dump(serialized_dict, f)

    @classmethod
    def deserialize_complex_dict(cls, path: str) -> defaultdict:
        """Deserialize a defaultdict of (DataFrame, dict) tuples from a single JSON file"""
        with open(path, 'r') as f:
            serialized_dict = json.load(f)
        result = defaultdict(list)
        for key, pairs in serialized_dict.items():
            for serialized_df, d in pairs:
                # Deserialize DataFrame
                deserialized_data = []
                for row in serialized_df['data']:
                    deserialized_row = [cls._deserialize_cell(cell) for cell in row]
                    deserialized_data.append(deserialized_row)
                df = pd.DataFrame(
                    data = deserialized_data,
                    columns = serialized_df['columns'],
                    index = serialized_df['index']
                )
                if 'dtypes' in serialized_df:
                    for col, dtype_str in serialized_df['dtypes'].items():
                        if col in df.columns:
                            try:
                                if 'int' in dtype_str:
                                    df[col] = pd.to_numeric(df[col], errors = 'coerce').fillna(0).astype(int)
                                elif 'float' in dtype_str:
                                    df[col] = pd.to_numeric(df[col], errors = 'coerce')
                            except:
                                pass
                result[key].append((df, d))
        return result


class _LazyUnilectinData(defaultdict):
    """defaultdict of UniLectin (DataFrame, dict) tuples that is only deserialized from disk on first access, keeping imports fast."""

    def _load(self):
        if not dict.__len__(self):
            dict.update(self, ComplexDictSerializer.deserialize_complex_dict(this_dir / "unilectin_data.json"))
        return self


for _method in ['__getitem__', '__contains__', '__iter__', '__len__', '__repr__', '__eq__', 'keys', 'values', 'items', 'get', 'copy']:
    setattr(_LazyUnilectinData, _method, lambda self, *args, _method = _method: getattr(defaultdict, _method)(self._load(), *args))
unilectin_data = _LazyUnilectinData(list)


def convert_ID(input_ID, output_format = 'iupac'):
    """ Convert an input glycan from any format into any specified format.
    Args:
    input_ID (str): glycan sequence or ID
    output_format (str): authorized formats are: 'glytoucan', 'ID', 'iupac', 'glycam', 'wurcs', 'glycoct', 'smiles', 'oxford'
    Returns:
    String of the converted input glycan in the desired format
    """
    for key, entry in glycoshape_mirror.items():
        if key == input_ID :
            return entry.get(output_format, None)
        for format in ['ID', 'iupac', 'glycam', 'wurcs', 'glycoct', 'smiles', 'oxford'] :
            if entry.get(format) == input_ID:
                if output_format == 'glytoucan' :
                    return key
                else:
                    return entry.get(output_format, None)
    if output_format in ('iupac', 'smiles') and not re.fullmatch(r'[A-Za-z0-9]+', input_ID):
        try:
            iupac = canonicalize_iupac(input_ID)
            if in_lib(iupac, lib):
                return iupac if output_format == 'iupac' else glycan_to_smiles(iupac)
        except Exception:
            pass
    return "Not Found"


def resolve_ambiguous_glycan(glycan, species = "Homo_sapiens"):
    """Maps an underspecified or floating-bit glycan onto the fully specified structures GlycoShape actually has.
    Args:
        glycan (str): IUPAC glycan sequence, possibly with '?'/'/' wildcards or a '{...}' floating bit
        species (str): Species whose biosynthesis is used to narrow linkage ambiguities
    Returns:
        list: Compatible GlycoShape IUPAC sequences
    """
    glycan = max_specify_glycan(canonicalize_iupac(glycan), species = species)
    available = get_glycoshape_IUPAC()
    if glycan in available:
        return [glycan]
    candidates = get_possible_topologies(glycan) if '{' in glycan else [glycan]
    if hits := [c for c in candidates if c in available]:
        return hits
    return sorted({a for c in candidates for a in available if compare_glycans(a, c)})


def fetch_pdbs(glycan, stereo = None, my_path = None):
    """Given a glycan sequence, will query first GlycoShape and then UniLectin for appropriate PDB files.
    Args:
    glycan (str): glycan sequence, preferably in IUPAC-condensed
    stereo (str, optional): specification of whether reducing end alpha or beta is desired
    my_path (Path, optional): custom path to PDB folder
    Returns:
    List of Paths for GlycoShape and list of get_annotation output tuples for UniLectin
    """
    stereo = _default_stereo(glycan, stereo)
    if my_path is None and any(c in glycan for c in '?/{') and glycan not in get_glycoshape_IUPAC():
        resolved = resolve_ambiguous_glycan(glycan)
        if not resolved:
            raise FileNotFoundError(f"No GlycoShape structure is compatible with the ambiguous glycan: {glycan}")
        print(f"Ambiguous glycan {glycan} resolved to {resolved[0]}" + (f" ({len(resolved)-1} further matches)" if len(resolved) > 1 else ""))
        glycan = resolved[0]
    glycan_path = (get_global_path() if global_path is None else global_path) / glycan if my_path is None else Path(my_path)
    if not os.path.exists(glycan_path) or not os.listdir(glycan_path):
        print(f"Glycan {glycan} not found locally. Downloading from GlycoShape...")
        try:
            download_from_glycoshape(glycan)
            if not os.path.exists(glycan_path) or not os.listdir(glycan_path):
                raise FileNotFoundError(f"Download failed or no structures available for glycan: {glycan}")
        except Exception as e:
            print(f"GlycoShape download failed: {e}. Trying UniLectin as fallback...")
            if glycan in unilectin_data:
                matching_pdbs = [(res, inty) for res, inty in unilectin_data[glycan] if res.IUPAC.tolist()[0].endswith(stereo[0]) or f"({stereo[0]}1-1)" in res.IUPAC.tolist()[0]]
                if not matching_pdbs:
                    raise FileNotFoundError(f"No PDB files with '{stereo}' stereochemistry found for glycan: {glycan}")
                return matching_pdbs
            else:
                raise FileNotFoundError(f"Could not find glycan {glycan} in GlycoShape or UniLectin: {e}")
    matching_pdbs = [glycan_path / pdb for pdb in sorted(os.listdir(glycan_path), key = lambda f: (len(f), f)) if stereo in pdb]
    if not matching_pdbs:
        fallback = 'alpha' if stereo == 'beta' else 'beta'
        matching_pdbs = [glycan_path / pdb for pdb in sorted(os.listdir(glycan_path), key = lambda f: (len(f), f)) if fallback in pdb]
        if not matching_pdbs:
            raise FileNotFoundError(
                f"No PDB files with '{stereo}' or '{fallback}' stereochemistry found for glycan: {glycan}")
    return matching_pdbs


def get_glycoshape_IUPAC(fresh = False):
    """Retrieves a list of available glycans from GlycoShape database.
    Args:
    fresh (bool): If True, fetches data directly from GlycoShape API.
                     If False, uses cached data from the local mirror.
    Returns:
        set: Set of IUPAC-formatted glycan sequences available in the database.
    """
    if fresh:
        import requests
        return set(entry['iupac'] for entry in requests.post('https://glycoshape.org/api/search', json = {'search_string': '', 'search_type': 'all'}).json()['results'])
    else:
        return set(entry["iupac"] for entry in glycoshape_mirror.values())


def get_glycoshape_glycans(fresh = False):
    """Returns the available GlycoShape structures as a GlycoDataFrame, queryable by motif via .glyco_filter().
    Args:
        fresh (bool): If True, restricts to what the GlycoShape API currently lists as available.
    Returns:
        GlycoDataFrame: One row per structure, with 'glycan' plus every mirrored ID format
    """
    entries = [dict(entry, glytoucan = key) for key, entry in glycoshape_mirror.items()]
    if fresh:
        import requests
        available = set(entry['ID'] for entry in requests.post('https://glycoshape.org/api/search', json = {'search_string': '', 'search_type': 'all'}).json()['results'])
        entries = [e for e in entries if e.get('ID') in available]
    cols = ['iupac', 'glytoucan', 'ID', 'glycam', 'wurcs', 'glycoct', 'smiles', 'oxford']
    df = pd.DataFrame([{c: e.get(c) for c in cols} for e in entries]).rename(columns = {'iupac': 'glycan'})
    return GlycoDataFrame(df, name = 'GlycoShape', provenance = {'source': 'GlycoShape', 'mirror': json_path.stem})


def download_from_glycoshape(IUPAC):
    """Downloads PDB files for a given IUPAC sequence from the GlycoShape database, replacing any cluster files already in its folder and keeping the download's metadata, with its cluster frequencies, as glycoshape.json.
    Args:
        IUPAC (str): IUPAC-formatted glycan sequence to download.
    Returns:
        bool: False if IUPAC is improperly formatted, None otherwise.
    """
    if IUPAC[-1]==']':
        print('This IUPAC is not formatted properly: ignored')
        return False
    IUPAC_clean = canonicalize_iupac(IUPAC)
    base_path = get_global_path() if global_path is None else global_path
    outpath = base_path / IUPAC_clean
    gly_id = None
    for key, entry in _mirror_newest_first:
        if entry.get('iupac') == IUPAC or entry.get('iupac') == IUPAC_clean:
            gly_id = key
            break
    if not gly_id:
        raise ValueError(f"Could not find GlyToucan ID for IUPAC: {IUPAC}")
    download_url = f"https://glycoshape.org/api/download/{gly_id}"
    import requests
    response = requests.get(download_url)
    response.raise_for_status()
    os.makedirs(outpath, exist_ok = True)
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "glycan.zip"
        with open(zip_path, "wb") as f:
            f.write(response.content)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(tmpdir)
        new_format_files = list(Path(tmpdir).rglob("PDB/*.pdb"))
        if new_format_files or any(Path(tmpdir).rglob("*.PDB.pdb")):
            for stale in list(outpath.glob("cluster*_*.pdb")) + list(outpath.glob("glycoshape.json")):
                stale.unlink()
            if (Path(tmpdir) / "data.json").is_file():
                shutil.copy(str(Path(tmpdir) / "data.json"), str(outpath / "glycoshape.json"))
        if new_format_files:
            for pdb_file in new_format_files:
                stereo = pdb_file.stem
                if stereo not in ['alpha', 'beta']:
                    continue
                with open(pdb_file, 'r') as f:
                    lines = f.readlines()
                model_num, current_lines = 0, []
                for line in lines:
                    if line.startswith('MODEL'):
                        model_num = int(line.split()[1])
                        current_lines = []
                    elif line.startswith('ENDMDL'):
                        if current_lines:
                            cluster_name = f"cluster{model_num-1}_{stereo}.pdb"
                            with open(outpath / cluster_name, 'w') as out:
                                out.writelines(current_lines)
                    else:
                        current_lines.append(line)
        else:
            for item in Path(tmpdir).rglob("*.PDB.pdb"):
                if "cluster" in item.name and ("_alpha" in item.name or "_beta" in item.name):
                    new_name = item.name.replace(".PDB.", ".")
                    shutil.copy(str(item), str(outpath / new_name))


def extract_3D_coordinates(pdb_file):
    """Extracts 3D coordinates from a PDB file and returns them as a DataFrame.
    Args:
        pdb_file (str): Path to the PDB file.
    Returns:
        pd.DataFrame: DataFrame containing extracted atom coordinates with columns for
                     atom information, coordinates, and properties.
    """
    permitted = set(map_dict.keys()) | NON_MONO
    # Define column names for the DataFrame
    columns = ['record_name', 'atom_number', 'atom_name', 'monosaccharide', 'chain_id', 'residue_number',
               'x', 'y', 'z', 'occupancy', 'temperature_factor', 'element']
    has_protein, has_hetatm = False, False
    with open(pdb_file, 'r') as pdb_f:
        lines = pdb_f.readlines()
    for line in lines:
        if line.startswith(('SEQRES', 'DBREF')):  # Protein sequence indicators
            has_protein = True
        if line.startswith('HETATM'):
            has_hetatm = True
        if has_protein and has_hetatm:
            break
    # Open the PDB file for reading
    relevant_lines = [line for line in lines if line.startswith('HETATM')] if has_protein else [line for line in lines if line.startswith('ATOM')]
    # Handle NMR structures by relabeling chain IDs
    has_model = any(line.startswith('MODEL') for line in lines)
    if has_model and ((has_protein and has_hetatm) or not has_protein):
        modified_lines, current_model = [], 0
        record_type = 'HETATM' if has_protein else 'ATOM'
        for line in lines:
            if line.startswith('MODEL'):
                current_model = int(line.split()[1])
            elif line.startswith(record_type):
                # Relabel chain ID (at position 21)
                modified_line = f"{line[:21]}{chr(ord('A') + current_model - 1)}{line[22:]}"
                modified_lines.append(modified_line)
        relevant_lines = modified_lines
    # Read the relevant lines into a DataFrame using fixed-width format
    out = pd.read_fwf(StringIO(''.join(relevant_lines)), names = columns, dtype = {'chain_id': str},
                      colspecs = [(0, 6), (6, 11), (12, 16), (17, 20), (20, 22), (22, 26),
                                  (30, 38), (38, 46), (46, 54), (54, 60), (60, 66), (76, 78)])
    for col in ['x', 'y', 'z', 'occupancy', 'temperature_factor']:
        out[col] = pd.to_numeric(out[col], errors = 'coerce')
    out = out.dropna(subset = ['x', 'y', 'z'])
    out['chain_id'] = out['chain_id'].fillna('')  # a blank chain column, as GlycoShape writes it, would otherwise make every (chain_id, residue_number) key unequal to itself
    return out[out.monosaccharide.isin(permitted)].reset_index(drop = True)


def make_atom_contact_table(coord_df, threshold = 10, mode = 'exclusive'):
    """Creates a contact table showing distances between atoms in a PDB structure.
    Args:
        coord_df (pd.DataFrame): Dataframe of coordinates from extract_3D_coordinates.
        threshold (float): Maximum distance to consider, longer distances set to threshold+1.
        mode (str): 'exclusive' to exclude intra-residue distances, 'inclusive' to include them.
    Returns:
        pd.DataFrame: Matrix of distances between atoms.
    """
    mono_nomenclature = 'IUPAC' if 'IUPAC' in coord_df else 'monosaccharide'
    coords = coord_df[['x', 'y', 'z']].values
    distances = cdist(coords, coords)
    labels = [f"{num}_{mono}_{atom}_{anum}" for num, mono, atom, anum in
              zip(coord_df['residue_number'], coord_df[mono_nomenclature], coord_df['atom_name'], coord_df['atom_number'])]
    if mode == 'exclusive':
        # Mask intra-residue distances
        mask = coord_df['residue_number'].values[:, np.newaxis] != coord_df['residue_number'].values
        distances = np.where(mask, np.where(distances <= threshold, distances, threshold + 1), 0)
    else:
        distances = np.where(distances <= threshold, distances, threshold + 1)
    return pd.DataFrame(distances, index = labels, columns = labels)


def make_monosaccharide_contact_table(coord_df, threshold = 10, mode = 'binary'):
    """Creates a contact table at the monosaccharide level rather than atom level.
    Args:
        coord_df (pd.DataFrame): Dataframe of coordinates from extract_3D_coordinates.
        threshold (float): Maximum distance to consider.
        mode (str): 'binary' for binary contact matrix, 'distance' for distance values,
                   'both' to return both matrices.
    Returns:
        pd.DataFrame or list: Contact table(s) between monosaccharides.
    """
    mono_nomenclature = 'IUPAC' if 'IUPAC' in coord_df.columns else 'monosaccharide'
    sorted_df = coord_df.sort_values('residue_number', kind = 'stable')
    residues, starts = np.unique(sorted_df['residue_number'].values, return_index = True)
    labels = [f"{i}_{mono}" for i, mono in zip(residues, sorted_df[mono_nomenclature].values[starts])]
    coords = sorted_df[['x', 'y', 'z']].values
    # Minimum inter-atomic distance for every residue pair, reduced blockwise from the full atom distance matrix
    min_dist = np.minimum.reduceat(np.minimum.reduceat(cdist(coords, coords), starts, axis = 0), starts, axis = 1)
    in_contact = min_dist <= threshold
    binary_matrix = np.where(in_contact, 0.0, 1.0)
    dist_matrix = np.where(in_contact, min_dist, float(threshold + 1))
    if mode == 'binary':
        return pd.DataFrame(binary_matrix, index = labels, columns = labels)
    if mode == 'distance':
        return pd.DataFrame(dist_matrix, index = labels, columns = labels)
    return [pd.DataFrame(binary_matrix, index = labels, columns = labels),
            pd.DataFrame(dist_matrix, index = labels, columns = labels)]


def focus_table_on_residue(table, residue) :
    """Filters a monosaccharide contact table to keep only one residue type.
    Args:
        table (pd.DataFrame): Monosaccharide contact table.
        residue (str): Residue type to focus on (e.g., 'MAN').
    Returns:
        pd.DataFrame: Filtered contact table.
    """
    mask = table.columns.str.contains(residue, regex = False)
    return table.loc[mask, mask]


def get_contact_tables(glycan, stereo = None, level = "monosaccharide", my_path = None):
    """Gets contact tables for a given glycan across all its PDB structures.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' to select stereochemistry.
        level (str): 'monosaccharide' or 'atom' to determine detail level.
        my_path (str, optional): Custom path to PDB folders.
    Returns:
        list: List of contact tables for each PDB structure.
    """
    stereo = _default_stereo(glycan, stereo)
    dfs, _ = annotation_pipeline(glycan, my_path = my_path, threshold = 3.5, stereo = stereo)
    if level == "monosaccharide":
        return [make_monosaccharide_contact_table(df, mode = 'distance', threshold = 200) for df in dfs if len(df) > 0]
    else:
        return [make_atom_contact_table(df, mode = 'distance', threshold = 200) for df in dfs if len(df) > 0]


@rescue_glycans
def inter_structure_variability_table(glycan, stereo = None, mode = 'standard', my_path = None, fresh = False):
    """Creates a table showing stability of atom/monosaccharide positions across different PDB structures of the same glycan.
    Args:
        glycan (str or list): Glycan in IUPAC sequence or list of contact tables.
        stereo (str, optional): 'alpha' or 'beta' to select stereochemistry.
        mode (str): 'standard', 'amplify', or 'weighted' for different calculation methods.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
    Returns:
        pd.DataFrame: Variability table showing how much positions vary across structures.
    """
    dfs = get_contact_tables(glycan, _default_stereo(glycan, stereo), my_path = my_path) if isinstance(glycan,
                                                                                                       str) else glycan
    if len(dfs) < 1:
        return pd.DataFrame()
    columns = dfs[0].columns
    values_array = np.array([df.values for df in dfs])
    mean_values = np.mean(values_array, axis = 0)
    deviations = np.abs(values_array - mean_values)
    if mode == 'weighted':
        weights = np.array(get_cluster_frequencies(glycan, my_path = my_path) if isinstance(glycan, str) else [100.0]) / 100
        weights = [1.0] * len(dfs) if len(weights) != len(dfs) else weights
        result = np.average(deviations, weights = weights, axis = 0)
    elif mode == 'amplify':
        result = np.sum(deviations, axis = 0) ** 2
    else:  # standard mode
        result = np.sum(deviations, axis = 0)
    return pd.DataFrame(result, columns = columns, index = columns)


@rescue_glycans
def inter_structure_torsion_variability(glycan, stereo = None, mode = 'standard', my_path = None, fresh = False):
    """Creates a table showing variability of torsion angles across different PDB structures of the same glycan.
    Args:
        glycan (str): Glycan in IUPAC sequence.
        stereo (str, optional): 'alpha' or 'beta' to select stereochemistry.
        mode (str): 'standard', 'amplify', or 'weighted' for different calculation methods.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
    Returns:
        pd.DataFrame: Variability table showing how much torsion angles vary across structures.
    """
    stereo = _default_stereo(glycan, stereo)
    dfs, int_dicts = annotation_pipeline(glycan, threshold = 3.5, stereo = stereo, my_path = my_path)
    if len(dfs) < 1:
        return pd.DataFrame()
    torsion_tables = []
    for df, int_dict in zip(dfs, int_dicts):
        if len(df) > 0:
            torsion_df = get_glycosidic_torsions(df, int_dict)
            if len(torsion_df) > 0:
                torsion_tables.append(torsion_df)
    if len(torsion_tables) < 2:
        return pd.DataFrame()
    linkages = torsion_tables[0]['linkage'].tolist()
    aligned = [table.drop_duplicates('linkage').set_index('linkage').reindex(linkages) for table in torsion_tables]
    phi_values = np.array([table['phi'].to_numpy(dtype = float) for table in aligned])
    psi_values = np.array([table['psi'].to_numpy(dtype = float) for table in aligned])
    omega_values = np.array([table['omega'].to_numpy(dtype = float) for table in aligned])
    weights = np.array(get_cluster_frequencies(glycan, my_path = my_path), dtype = float) if mode == 'weighted' else np.ones(len(torsion_tables))
    weights = weights if len(weights) == len(torsion_tables) else np.ones(len(torsion_tables))

    def circular_std(angles):
        valid = pd.notna(angles)
        if not valid.any():
            return np.nan
        angles_rad = np.radians(angles[valid].astype(float))
        R = min(np.hypot(np.average(np.cos(angles_rad), weights = weights[valid]), np.average(np.sin(angles_rad), weights = weights[valid])), 1.0)
        return np.degrees(np.sqrt(-2 * np.log(R))) if R > 0 else 180.0

    phi_variability = [circular_std(phi_values[:, i]) for i in range(len(linkages))]
    psi_variability = [circular_std(psi_values[:, i]) for i in range(len(linkages))]
    omega_variability = [circular_std(omega_values[:, i]) for i in range(len(linkages))]
    if mode == 'amplify':
        phi_variability = [v**2 if not np.isnan(v) else np.nan for v in phi_variability]
        psi_variability = [v**2 if not np.isnan(v) else np.nan for v in psi_variability]
        omega_variability = [v**2 if not np.isnan(v) else np.nan for v in omega_variability]
    return pd.DataFrame({
        'linkage': linkages,
        'phi_variability': phi_variability,
        'psi_variability': psi_variability,
        'omega_variability': omega_variability
    })


@rescue_glycans
def calculate_torsion_flexibility_per_residue(glycan, mode = 'standard', stereo = None, my_path = None):
    """Calculates torsion angle flexibility for each monosaccharide based on its participating linkages.
    Args:
        glycan (str): IUPAC glycan sequence.
        mode (str): 'standard', 'amplify', or 'weighted' for calculation method.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
    Returns:
        dict: Mapping of residue_number to torsion flexibility value.
    """
    stereo = _default_stereo(glycan, stereo)
    torsion_var = inter_structure_torsion_variability(glycan, stereo = stereo, mode = mode, my_path = my_path)
    if len(torsion_var) == 0:
        return {}
    residue_torsion_flex = {}
    for _, row in torsion_var.iterrows():
        linkage = row['linkage']
        residue_nums = [int(match.group()) for match in re.finditer(r'(\d+)(?=_)', linkage)]
        if len(residue_nums) >= 2:
            donor_res, acceptor_res = residue_nums[0], residue_nums[1]
            torsion_vals = [row['phi_variability'], row['psi_variability']]
            if pd.notna(row['omega_variability']):
                torsion_vals.append(row['omega_variability'])
            mean_torsion = np.nanmean(torsion_vals)
            if donor_res not in residue_torsion_flex:
                residue_torsion_flex[donor_res] = []
            if acceptor_res not in residue_torsion_flex:
                residue_torsion_flex[acceptor_res] = []
            residue_torsion_flex[donor_res].append(mean_torsion)
            residue_torsion_flex[acceptor_res].append(mean_torsion)
    return {res: np.nanmean(vals) if vals else np.nan for res, vals in residue_torsion_flex.items()}


@rescue_glycans
def make_correlation_matrix(glycan, stereo = None, my_path = None):
    """Computes a Pearson correlation matrix between residue positions across structures.
    Args:
        glycan (str or list): Glycan in IUPAC sequence or list of contact tables.
        stereo (str, optional): 'alpha' or 'beta' to select stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
    Returns:
        pd.DataFrame: Correlation matrix showing relationships between residue positions.
    """
    dfs = get_contact_tables(glycan, _default_stereo(glycan, stereo), my_path = my_path) if isinstance(glycan,
                                                                                                       str) else glycan
    if len(dfs) < 1:
        return pd.DataFrame()
    corr_sum = np.zeros((len(dfs[0]), len(dfs[0])))
    # Calculate the correlation matrix based on the distances
    for df in dfs:
        corr_sum += np.corrcoef(df.values, rowvar = False)
    return pd.DataFrame(corr_sum / len(dfs), columns = dfs[0].columns, index = dfs[0].columns)


@rescue_glycans
def inter_structure_frequency_table(glycan, stereo = None, threshold = 5, my_path = None, mode = 'standard', fresh = False):
    """Creates a table showing frequency of contacts between residues across structures.
    Args:
        glycan (str or list): Glycan in IUPAC sequence or list of contact tables.
        stereo (str, optional): 'alpha' or 'beta' to select stereochemistry.
        threshold (float): Maximum distance for determining a contact.
        my_path (str, optional): Custom path to PDB folders.
        mode (str): 'standard' to count contacts across structures, 'weighted' for the population-weighted contact probability (0-1),
                   weighting each structure by its GlycoShape cluster frequency.
        fresh (bool): If True, fetches fresh cluster frequencies.
    Returns:
        pd.DataFrame: Table of contact frequencies across structures.
    """
    dfs = get_contact_tables(glycan, _default_stereo(glycan, stereo), my_path = my_path) if isinstance(glycan,
                                                                                                       str) else glycan
    if len(dfs) < 1:
        return pd.DataFrame()
    if mode == 'weighted':
        weights = np.array(get_cluster_frequencies(glycan, my_path = my_path) if isinstance(glycan, str) else [100.0])
        weights = [1.0] * len(dfs) if len(weights) != len(dfs) else weights
        return pd.DataFrame(np.average([df.values < threshold for df in dfs], weights = weights, axis = 0), columns = dfs[0].columns, index = dfs[0].columns)
    # Sum up the thresholded DataFrames to create the final DataFrame
    return pd.DataFrame(sum(df.values < threshold for df in dfs), columns = dfs[0].columns, index = dfs[0].columns)


def extract_binary_interactions_from_PDB(coordinates_df):
    """Extracts binary interactions between C1/C2 atoms and oxygen atoms from coordinates.
    Args:
        coordinates_df (pd.DataFrame): Coordinate dataframe from extract_3D_coordinates.
    Returns:
        pd.DataFrame or list of pd.DataFrame: DataFrame with columns 'Atom', 'Column', and 'Value'
        showing interactions. Returns a list of DataFrames if multiple chains are present.
    """
    # Check if multiple chains exist
    unique_chains = coordinates_df['chain_id'].unique()
    if len(unique_chains) > 1:
        return [process_interactions(coordinates_df[coordinates_df['chain_id'] == chain]) for chain in unique_chains]
    else:
        return process_interactions(coordinates_df)


def process_interactions(coordinates_df):
    """Extracts binary interactions between C1/C2 atoms and oxygen atoms from coordinates.
    Args:
        coordinates_df (pd.DataFrame): Coordinate dataframe from extract_3D_coordinates.
    Returns:
        pd.DataFrame: DataFrame with columns 'Atom', 'Column', and 'Value' showing interactions.
    """
    # First check if we only have one monosaccharide
    unique_residues = coordinates_df['residue_number'].nunique()
    oxygen_mask = coordinates_df['atom_name'].isin({'O1', 'O2', 'O3', 'O4', 'O5', 'O6', 'O8', 'O9', 'S1'})
    # The anomeric carbon is the one bonded to an oxygen of another residue, which holds for ketoses whose residue code C2_PATTERN does not list; the name decides only a residue that carries no linkage
    is_c2 = coordinates_df['monosaccharide'].str.contains(C2_PATTERN, na = False)
    candidates = coordinates_df['atom_name'].isin({'C1', 'C2'})
    cand, oxy = coordinates_df[candidates], coordinates_df[oxygen_mask]
    linked = (cdist(cand[['x', 'y', 'z']].values, oxy[['x', 'y', 'z']].values) < 1.75) & (cand['residue_number'].values[:, None] != oxy['residue_number'].values)
    anomeric = dict(zip(cand['residue_number'].values[linked.any(1)], cand['atom_name'].values[linked.any(1)]))
    carbon_mask = candidates & coordinates_df['residue_number'].map(anomeric).fillna(pd.Series(np.where(is_c2, 'C2', 'C1'), index = coordinates_df.index)).eq(coordinates_df['atom_name'])
    carbons = coordinates_df[carbon_mask]
    oxygens = coordinates_df[oxygen_mask]
    c_coords = carbons[['x', 'y', 'z']].values
    o_coords = oxygens[['x', 'y', 'z']].values
    c_residues = carbons['residue_number'].values
    o_residues = oxygens['residue_number'].values
    c_labels = [f"{r}_{m}_{a}" for r, m, a in zip(carbons['residue_number'], carbons['monosaccharide'], carbons['atom_name'])]
    o_labels = [f"{r}_{m}_{a}" for r, m, a in zip(oxygens['residue_number'], oxygens['monosaccharide'], oxygens['atom_name'])]
    interactions = []
    if unique_residues == 2 and "ROH" in coordinates_df.monosaccharide.tolist():
        roh_oxygens = oxygens[oxygens['monosaccharide'] == 'ROH']
        if not roh_oxygens.empty:
            roh_coord = roh_oxygens[['x', 'y', 'z']].values[0]
            # Find C1 of the monosaccharide and O1 of ROH
            for i, c_label in enumerate(c_labels):
                if carbons.iloc[i]['monosaccharide'] != 'ROH' and carbons.iloc[i]['atom_name'] in {'C1', 'C2'}:
                    distance = np.linalg.norm(roh_coord - c_coords[i])
                    interactions.append({
                        'Atom': c_label,
                        'Column': f"{roh_oxygens['residue_number'].iloc[0]}_ROH_O1",
                        'Value': distance
                    })
    else:
        for i, c_label in enumerate(c_labels):
            distances = np.linalg.norm(o_coords - c_coords[i], axis = 1)
            # A residue bonded to a later-numbered one (a reducing end written last) links to it, all others to the closest earlier residue
            bonded_later = (o_residues > c_residues[i]) & (distances < 1.7)
            mask = bonded_later if np.any(bonded_later) else (o_residues < c_residues[i])
            if np.any(mask):
                min_idx = np.where(mask)[0][np.argmin(distances[mask])]
                interactions.append({
                    'Atom': c_label,
                    'Column': o_labels[min_idx],
                    'Value': distances[min_idx]
                })
    # Keep the minimum distance per (source, target) monosaccharide pair, ordered by pair
    best = {}
    for interaction in interactions:
        pair = ('_'.join(interaction['Atom'].split('_')[:2]), '_'.join(interaction['Column'].split('_')[:2]))
        if pair not in best or interaction['Value'] < best[pair]['Value']:
            best[pair] = interaction
    return pd.DataFrame([best[pair] for pair in sorted(best)])


def create_mapping_dict_and_interactions(df, valid_fragments, n_glycan, furanose_end, d_end, is_protein_complex, reducing_methyl = False):
    """Creates mapping dictionaries for converting PDB residue names to IUPAC notation.
    Args:
        df (pd.DataFrame): Interaction dataframe from extract_binary_interactions_from_PDB.
        valid_fragments (set): Valid monosaccharide link fragments from glycowork.
        n_glycan (bool): If True, applies N-glycan-specific corrections.
        furanose_end (bool): If True, considers furanose forms for terminal residues.
        d_end (bool): If True, considers D-form for terminal residues.
        is_protein_complex (bool): If True, assumes glycan comes from protein-glycan PDB
    Returns:
        tuple: (mapping_dict, interaction_dict) for PDB to IUPAC conversion.
    """
    special_cases = {'Man(a1-4)', '-R', 'Neu5Ac(a1-1)'} | {f'{m}({ab}1-1)' for m in _C1_REDUCING for ab in 'ab'} | {f'{m}({ab}2-1)' for m in _C2_REDUCING for ab in 'ab'}

    def d_conversion(mono, trigger, i = 1):
        if mono.startswith(trigger):
            d_version = f"D-{mapped_to_check}"
            if d_version in valid_fragments or (i == 0 and d_end):
                return d_version
        return mono

    donors = set(df['Atom'].str.rsplit('_', n = 1).str[0])
    acceptors = set(df['Column'].str.rsplit('_', n = 1).str[0])
    reducing_end = (acceptors - donors).pop() if (acceptors - donors) else '1_ROH'
    reducing_res = reducing_end.split('_')[1]
    if reducing_res in map_dict and reducing_res != 'ROH':
        reducing_base = map_dict[reducing_res].split('(')[0]
        if reducing_methyl:
            stem = re.sub(r'(?:\dS)+$', '', reducing_base)
            reducing_base = f"{stem}{'2' if stem in _C2_REDUCING else '1'}Me{reducing_base[len(stem):]}"
        mapping_dict = {reducing_end: reducing_base}
    else:
        mapping_dict = {reducing_end: '-R'}
    interaction_dict, interaction_dict2 = {}, {}
    furanose_map = {'Fru': 'Fruf', 'Gal': 'Galf', 'Ara': 'Araf', 'D-Ara': 'D-Araf'}
    for i, row in df.iterrows():
        first_mono = row['Atom']
        second_mono = row['Column']
        mono = first_mono.rsplit('_', 1)[0]
        second_mono_base = second_mono.rsplit('_', 1)[0]
        first_val = ''.join(re.findall(r'\d+', first_mono.split('_')[-1]))
        last_val = ''.join(re.findall(r'\d+', second_mono.split('_')[-1]))
        mapped_to_check = f"{map_dict[mono.split('_')[1]]}{first_val}-{last_val})"
        mapped_to_check = d_conversion(mapped_to_check, 'Ara', i = i)
        mono_type = mapped_to_check.split('(')[0]
        if i == 0 and is_protein_complex:
            mapped_to_check2 = f"{map_dict[second_mono_base.split('_')[1]].split('(')[0]}"
            if mapped_to_check2 in valid_fragments:
                mapping_dict[second_mono_base] = f"{map_dict[second_mono_base.split('_')[1]]}1-1)"
            elif f"{mapped_to_check2}f" in valid_fragments:
                mapping_dict[second_mono_base] = f"{furanose_map[mapped_to_check2]}{map_dict[second_mono_base.split('_')[1]][len(mapped_to_check2):]}1-1)"
        if (mapped_to_check not in valid_fragments and (mapped_to_check not in special_cases or furanose_end) and mono_type in furanose_map):
            mapped_to_check = furanose_map[mono_type] + mapped_to_check[len(mono_type):]
            mapped_to_check = d_conversion(mapped_to_check, 'Araf')
        if (mapped_to_check in valid_fragments) or (mapped_to_check in special_cases):
            mapped_to_use =  'Man(b1-4)' if (mapped_to_check == 'Man(a1-4)' and n_glycan) else mapped_to_check
            mapping_dict[mono] = mapped_to_use
            mono_key = f"{mono.split('_')[0]}_({mapped_to_use.split('(')[1]}"
            if mono in interaction_dict:
                if second_mono_base not in interaction_dict[mono]:
                    interaction_dict[mono].append(second_mono_base)
                    interaction_dict2[mono] = [mono_key]
                    interaction_dict2[mono_key] = [second_mono_base]
            else:
                interaction_dict[mono] = [second_mono_base]
                interaction_dict2[mono] = [mono_key]
                if mono_key in interaction_dict2:
                    interaction_dict2[mono_key].append(second_mono_base)
                else:
                    interaction_dict2[mono_key] = [second_mono_base]
    return mapping_dict, interaction_dict2


def extract_binary_glycontact_interactions(interaction_dict, mapping_dict):
    """Transforms PDB-based interactions into IUPAC binary interactions.
    Args:
        interaction_dict (dict): Dict of interactions from create_mapping_dict_and_interactions.
        mapping_dict (dict): Mapping dict from create_mapping_dict_and_interactions.
    Returns:
        list: List of binary interaction tuples in IUPAC format.
    """
    result = []
    for k, v in interaction_dict.items():
        new_k = k.split('_')[1].replace('(', '').replace(')', '') if '(' in k else mapping_dict.get(k, '').split('(')[0]
        new_v = v[0].split('_')[1].replace('(', '').replace(')', '') if '(' in v[0] else mapping_dict.get(v[0], '').split('(')[0]
        result.append((new_k, new_v))
    return result


def extract_binary_glycowork_interactions(graph_output):
    """Extracts binary interactions from glycowork graph output.
    Args:
        graph_output (tuple): Output from glycan_to_graph function.
    Returns:
        list: List of binary interaction pairs.
    """
    mask_dic, adj_matrix = graph_output
    n = len(mask_dic)
    return [(mask_dic[k], mask_dic[j]) for k in range(n) for j in range(k + 1, n) if adj_matrix[k, j] == 1]


def glycowork_vs_glycontact_interactions(glycowork_interactions, glycontact_interactions) :
    """Compares binary interactions from glycowork and glycontact for validation.
    Args:
        glycowork_interactions (list): Interactions from glycowork.
        glycontact_interactions (list): Interactions from glycontact.
    Returns:
        bool: True if interactions are consistent (excluding special cases).
    """
    ignore_pairs = {('b1-4', '')} | {(f'{ab}1-1', '-R') for ab in 'ab'} | {(f'{ab}2-1', '-R') for ab in 'ab'} | {(m, f'{ab}1-1') for m in _C1_REDUCING for ab in 'ab'} | {(m, f'{ab}2-1') for m in _C2_REDUCING for ab in 'ab'}
    differences = set(glycontact_interactions) ^ set(glycowork_interactions)
    filtered_differences = [pair for pair in differences if pair not in ignore_pairs]
    return (not filtered_differences and len(glycontact_interactions) >= len(glycowork_interactions))


def check_reconstructed_interactions(interaction_dict) :
    """Verifies if the reconstructed glycan is connected as a single component.
    Args:
        interaction_dict (dict): Dictionary of interactions.
    Returns:
        bool: True if glycan is correctly reconstructed as a single connected component.
    """
    G = nx.Graph()
    # Add nodes and edges from dictionary interactions
    G.add_edges_from((node, neighbor) for node, neighbors in interaction_dict.items() for neighbor in neighbors)
    return nx.is_connected(G)


def annotate_pdb_data(pdb_dataframe, mapping_dict) :
    """Annotates PDB data with IUPAC nomenclature using the mapping dictionary.
    Args:
        pdb_dataframe (pd.DataFrame): DataFrame with PDB coordinates.
        mapping_dict (dict): Mapping from PDB to IUPAC nomenclature.
    Returns:
        pd.DataFrame: Annotated dataframe with IUPAC column.
    """
    pdb_dataframe = pdb_dataframe.copy()
    pdb_dataframe['lookup_key'] = pdb_dataframe['residue_number'].astype(str) + '_' + pdb_dataframe['monosaccharide']
    # Map values using the dictionary, falling back to original monosaccharide
    pdb_dataframe['IUPAC'] = pdb_dataframe['lookup_key'].map(mapping_dict).fillna(pdb_dataframe['monosaccharide'].map(lambda x: map_dict.get(x, x).split('(')[0]))
    # Drop temporary column
    return pdb_dataframe.drop('lookup_key', axis = 1)


def correct_dataframe(df):
    """Corrects monosaccharide assignments in the dataframe based on atom counts.
    Args:
        df (pd.DataFrame): Annotated dataframe from annotate_pdb_data.
    Returns:
        pd.DataFrame: Corrected dataframe with fixed monosaccharide assignments.
    """
    group_cols = ['chain_id', 'residue_number'] if len(df['chain_id'].unique()) > 1 else ['residue_number']
    c_counts = df[df['element'] == 'C'].groupby(group_cols).size()
    high_carbon_residues = c_counts[c_counts >= 7].index
    high_carbon = pd.Series(pd.MultiIndex.from_frame(df[group_cols]).isin(high_carbon_residues),
                            index = df.index) if len(group_cols) > 1 else df['residue_number'].isin(
        high_carbon_residues)
    # Apply replacements
    df.loc[(df['monosaccharide'] == 'GLC') & high_carbon, 'monosaccharide'] = 'NGA'
    df.loc[(df['monosaccharide'] == 'BGC') & high_carbon, 'monosaccharide'] = 'A2G'
    return df


def process_interactions_result(res, threshold, valid_fragments, n_glycan, furanose_end, d_end, is_protein_complex, glycan, df, reducing_methyl = False):
    """Process a single interaction result and return the annotation if valid."""
    if len(res) < 1:
        return pd.DataFrame(), {}
    if isinstance(threshold, float) or isinstance(threshold, int):
        res = res[res.Value < threshold].reset_index(drop = True)
    else:
        for thresh in sorted(threshold):
            res = res[res.Value < thresh].reset_index(drop = True)
            if len(res) > 0:
                break
    mapping_dict, interaction_dict = create_mapping_dict_and_interactions(res, valid_fragments,
                                                                          n_glycan, furanose_end, d_end,
                                                                          is_protein_complex, reducing_methyl)
    # Validate against glycowork
    glycowork_interactions = extract_binary_glycowork_interactions(glycan_to_graph(glycan))
    glycontact_interactions = extract_binary_glycontact_interactions(interaction_dict, mapping_dict)
    glycontact_interactions = [(x + 'f' if any(f'{x}f(' in s for s in valid_fragments) and not any(f'{x}(' in s for s in valid_fragments) else x,
                                y + 'f' if any(f'{y}f(' in s for s in valid_fragments) and not any(f'{y}(' in s for s in valid_fragments) else y)
                               for x, y in glycontact_interactions]
    if (glycowork_vs_glycontact_interactions(glycowork_interactions, glycontact_interactions) and
            check_reconstructed_interactions(interaction_dict)):
        annotated = annotate_pdb_data(df, mapping_dict)
        drop_mask = annotated['monosaccharide'].isin(NON_MONO)
        if reducing_methyl:
            drop_mask = drop_mask | (annotated['monosaccharide'] == 'ROH')
        return annotated[~drop_mask].reset_index(drop = True), interaction_dict
    return pd.DataFrame(), {}


def get_annotation(glycan, pdb_file, threshold = 3.5):
    """Annotates a PDB file with IUPAC nomenclature for a given glycan.
    Args:
        glycan (str): IUPAC glycan sequence.
        pdb_file (str): Path to PDB file.
        threshold (float or list): Distance threshold for interactions.
    Returns:
        tuple: (annotated_dataframe, interaction_dict) or (empty_dataframe, {}) if validation fails.
    """
    if isinstance(pdb_file, tuple):
        return pdb_file
    stat = os.stat(pdb_file)
    return _annotate(glycan, str(pdb_file), threshold if isinstance(threshold, (int, float)) else tuple(threshold), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize = 256)
def _annotate(glycan, pdb_file, threshold, mtime, size):
    """The body of get_annotation, memoized since one structure graph annotates every conformer two or three times over. The file's mtime and size are part of the key and unused otherwise, so a rewritten PDB is read again; a repeat call hands back the same objects, so do not modify them in place."""
    n_glycan = 'Man(b1-4)GlcNAc(b1-4)' in glycan or 'Man(b1-4)[Fuc(a1-3)]GlcNAc' in glycan
    furanose_end = glycan.endswith('f')
    d_end = glycan[glycan.rfind('-')-1] == "D"
    df = correct_dataframe(extract_3D_coordinates(pdb_file))
    reducing_methyl = ((df['monosaccharide'] == 'ROH') & (df['element'] == 'C')).any()
    unique_residues = set(df.monosaccharide.unique())
    if len(df) < 1:
        return pd.DataFrame(), {}
    is_protein_complex = df['record_name'].iloc[0] == 'HETATM'
    # Handle multiple instances of a single monosaccharide in protein complexes
    if is_protein_complex and ')' not in glycan:
        results = []
        for (res_num, chain) in df[['residue_number', 'chain_id']].drop_duplicates().values:
            instance_df = df[(df['residue_number'] == res_num) & (df['chain_id'] == chain)].copy()
            mono_type = instance_df['monosaccharide'].iloc[0]
            if glycan == map_dict[mono_type].split('(')[0]:
                # Create instance-specific mapping dictionary using the global map_dict
                instance_mapping = {f"{res_num}_{mono_type}": map_dict.get(mono_type, mono_type)}
                results.append((annotate_pdb_data(instance_df, instance_mapping), {}))
        return list(zip(*results)) if results else (pd.DataFrame(), {})
    if any(mm in unique_residues for mm in NON_MONO):
        # Process modified glycans
        to_modify_dict = {}
        dist_table = make_atom_contact_table(df)
        # Get residue mapping
        resdict = df.groupby('residue_number')['monosaccharide'].first().to_dict()
        # Process non-monosaccharide elements
        for key, val in resdict.items():
            if val in NON_MONO:
                element = f"{key}_{val}"
                contact_table = dist_table.filter(regex = f"^{element}_")
                # Filter contact table
                mask = ~contact_table.index.isin(contact_table.columns)
                filtered_table = contact_table.loc[mask]
                filtered_table = filtered_table[~filtered_table.index.str.split('_').str[2].str.contains('H')]
                # Find closest partner
                if not filtered_table.empty:
                    partners = filtered_table[filtered_table != 0].stack().idxmin()
                    sugar_partner = partners[0]
                    sugar_resnum, sugar, atom, _ = sugar_partner.split("_")
                    link_pos = re.findall(r'\d+', atom)[0]
                    modified_mono = sugar + link_pos + val
                    if modified_mono in CUSTOM_PDB:
                        to_modify_dict[int(sugar_resnum)] = modified_mono
                        to_modify_dict[key] = [modified_mono, sugar_resnum]
        # Apply modifications to dataframe
        grouped_mods = {}
        for residue_num, modification in to_modify_dict.items():
            target_residue = modification[1] if isinstance(modification, list) else residue_num
            if target_residue not in grouped_mods:
                grouped_mods[target_residue] = []
            grouped_mods[target_residue].append(modification)
        for target_residue, mods in grouped_mods.items():
            if len(mods) > 1:
                # Multiple modifications for same residue - combine them
                base = mods[0][0] if isinstance(mods[0], list) else mods[0]  # Get base from first mod
                base = base[:3]  # Extract just the base part (e.g., 'FUC')
                mod_parts = [mod[0][3:] if isinstance(mod, list) else mod[3:] for mod in mods]  # Get just the modification part (e.g., '2MEX')
                combined_mod = base + ''.join(sorted(mod_parts))  # Combine with sorted modifications
                df.loc[df['residue_number'] == int(target_residue), 'monosaccharide'] = combined_mod
            else:
                # Single modification - use original logic
                mod = mods[0]
                if isinstance(mod, str):
                    df.loc[df['residue_number'] == target_residue, 'monosaccharide'] = mod
                else:
                    monosaccharide, new_residue = mod
                    mask = df['residue_number'] == target_residue
                    df.loc[mask, 'monosaccharide'] = monosaccharide
                    df.loc[mask, 'residue_number'] = int(new_residue)
        df = df.sort_values('residue_number')
    if reducing_methyl and ')' not in glycan:
        annotated = annotate_pdb_data(df, {f"{res_num}_{mono}": glycan for res_num, mono in df[['residue_number', 'monosaccharide']].drop_duplicates().values})
        return annotated[~annotated['monosaccharide'].isin(NON_MONO | {'ROH'})].reset_index(drop = True), {}
    # Extract and validate linkages
    disaccharides = [di for di in get_k_saccharides([glycan], just_motifs = True)[0] if '?' not in di] if '(' in glycan else []
    valid_fragments = {f"{x.split(')')[0]})" for x in disaccharides} | ({min_process_glycans([glycan])[0][-1]} if is_protein_complex else set())
    chain_ids = df.chain_id.unique()
    # Handle multiple chains: extract each chain's interactions on demand and use the first one that successfully validates
    if len(chain_ids) > 1:
        expected_residue_count = glycan.count('(') + 1
        for chain in chain_ids:
            chain_df = df[df.chain_id == chain]
            chain_res = process_interactions(chain_df)
            if not chain_res.empty:
                max_residue = max(
                    max([int(atom.split('_')[0]) for atom in chain_res['Atom']]),
                    max([int(col.split('_')[0]) for col in chain_res['Column']])
                )
                if max_residue != expected_residue_count + (0 if is_protein_complex else 1):
                    continue
            result = process_interactions_result(chain_res, threshold, valid_fragments,
                                                 n_glycan, furanose_end, d_end, is_protein_complex, glycan,
                                                 chain_df, reducing_methyl)
            if len(result[0]) > 0:
                if len(result[1]) > 0:
                    result[1]['__pdb_path__'] = pdb_file
                return result
        # If no chain validates successfully
        return pd.DataFrame(), {}
    else:
        # Original single-chain behavior
        result = process_interactions_result(process_interactions(df), threshold, valid_fragments,
                                             n_glycan, furanose_end, d_end, is_protein_complex, glycan, df, reducing_methyl)
        if len(result[1]) > 0:
            result[1]['__pdb_path__'] = pdb_file
        return result


@rescue_glycans
def annotation_pipeline(glycan, pdb_file = None, threshold = 3.5, stereo = None, my_path = None) :
    """Combines all annotation steps to convert PDB files to IUPAC annotations.
    Args:
        glycan (str): IUPAC glycan sequence.
        pdb_file (str or list, optional): Path(s) to PDB file(s).
        threshold (float): Distance threshold for interactions.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (Path, optional): Custom path to PDB folder
    Returns:
        tuple: (dataframes_list, interaction_dicts_list) for all processed PDBs.
    """
    stereo = _default_stereo(glycan, stereo)
    if pdb_file is None:
        pdb_file = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    if not isinstance(pdb_file, list):
        pdb_file = [pdb_file]
    dfs, int_dicts = zip(*[get_annotation(glycan, pdb, threshold = threshold) for pdb in pdb_file])
    return dfs, int_dicts


def get_example_pdb(glycan, stereo = None, rng = None, my_path = None):
    """Gets a random example PDB file for a given glycan.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        rng (Random, optional): Random number generator instance.
        my_path (Path, optional): Custom path to pdb folder
    Returns:
        Path: Path to a randomly selected PDB file.
    """
    if rng is None:
        rng = Random(42)
    stereo = _default_stereo(glycan, stereo)
    matching_pdbs = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    cluster_frequencies = get_cluster_frequencies(glycan, my_path = my_path)
    weights = cluster_frequencies if len(cluster_frequencies) == len(matching_pdbs) else None
    return rng.choices(matching_pdbs, weights = weights)[0]


def monosaccharide_preference_structure(df, monosaccharide, threshold, mode = 'default'):
    """Finds preferred partners for a given monosaccharide.
    Args:
        df (pd.DataFrame): Monosaccharide distance table.
        monosaccharide (str): Target monosaccharide type.
        threshold (float): Minimum distance to exclude covalent bonds.
        mode (str): 'default', 'monolink', or 'monosaccharide' for different reporting formats.
    Returns:
        dict: Dictionary of preferred partners for the target monosaccharide.
    """
    entities = df.columns.tolist()
    preferred_partners = {}
    if '(' not in monosaccharide:
        mono_mask = [e.split('_')[1].split('(')[0] == monosaccharide for e in entities]
    else:
        mono_mask = [e.split('_')[1] == monosaccharide for e in entities]
    target_entities = [e for e, m in zip(entities, mono_mask) if m]
    for entity in target_entities:
        distances = df[entity]
        valid_distances = distances[(distances != 0) & (distances >= threshold)]
        if not valid_distances.empty:
            closest_partner = valid_distances.idxmin()
            preferred_partners[entity] = closest_partner
    if mode == 'default':
        return preferred_partners
    elif mode == 'monolink':
        return {k: v.split('_')[1] for k, v in preferred_partners.items()}
    else:  # mode == 'monosaccharide'
        return {k: v.split('_')[1].split('(')[0] for k, v in preferred_partners.items()}


def _finish(fig, filepath = ''):
    """Saves a figure if given a path, and shows it inline wherever that works; only an unsaved figure may open the system's image viewer, or a script saving many figures opens a window for each.
    Args:
        fig (viscose.Figure): The finished figure.
        filepath (str, optional): Path to save it to (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
    Returns:
        None: Saves and shows the figure.
    """
    if filepath:
        fig.save(filepath)
    fig.show(viewer = not filepath)


@rescue_glycans
def multi_glycan_monosaccharide_preference_structure(glycan, monosaccharide, stereo = None, threshold = 3.5, mode = 'default', filepath = '', palette = None):
    """Visualizes monosaccharide partner preferences across multiple structures.
    Args:
        glycan (str): IUPAC glycan sequence.
        monosaccharide (str): Target monosaccharide type.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        threshold (float): Minimum distance to exclude covalent bonds.
        mode (str): 'default', 'monolink', or 'monosaccharide' for different reporting formats.
        filepath (str, optional): Path to save the figure (.png, .pdf, .svg, .eps, .tif, or .pptx). If empty, no file is saved.
        palette (str, optional): viscose palette. If None, the one chosen with viscose.set_palette, else Aura.
    Returns:
        None: Displays a bar plot of partner frequencies.
    """
    stereo = _default_stereo(glycan, stereo)
    mono_tables = get_contact_tables(glycan, stereo = stereo)
    dict_list = [monosaccharide_preference_structure(dist, monosaccharide, threshold, mode) for dist in mono_tables]
    all_values = [v for d in dict_list for v in d.values()]
    if not all_values:
        return
    value_counts = Counter(all_values)
    fig, ax = vc.subplots(figsize = (6.4, 4.8), palette = palette)
    ax.bar(list(value_counts.keys()), list(value_counts.values()))
    ax.set_xlabel('Values')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Frequency for {monosaccharide} above {threshold} across structures')
    _finish(fig, filepath)


def _cluster_weights(clusters):
    """Turns a GlycoShape clusters dict into frequencies in percent by cluster index; an unclustered glycan counts as one cluster."""
    return [100.0] if list(clusters.values()) == ['None'] else list(clusters.values())


def get_cluster_frequencies(glycan, my_path = None):
    """Returns the cluster frequencies that belong to a glycan's cached GlycoShape structures.
    Args:
        glycan (str): IUPAC glycan sequence.
        my_path (str, optional): Custom path to the glycan's PDB folder.
    Returns:
        list: Frequencies in percent by cluster index, from the glycoshape.json that download_from_glycoshape keeps with the structures, else from the newest mirror entry, else [100.0].
    """
    saved = ((original_path if global_path is None else global_path) / glycan if my_path is None else Path(my_path)) / "glycoshape.json"
    if saved.is_file():
        with open(saved) as f:
            clusters = json.load(f).get("archetype", {}).get("clusters")
        if clusters:
            return _cluster_weights(clusters)
    return next((_cluster_weights(entry["clusters"]) for key, entry in _mirror_newest_first if entry["iupac"] == glycan), [100.0])


def get_all_clusters_frequency(fresh = False):
    """Extracts frequency data for all glycan clusters from GlycoShape.
    Args:
        fresh (bool): Kept for compatibility; GlycoShape no longer offers a bulk export, so frequencies come from the bundled mirror and from downloaded structures.
    Returns:
        dict: Dictionary mapping IUPAC sequences to cluster frequency lists as get_cluster_frequencies gives them: a cached folder's glycoshape.json first, so weights match the downloaded files, otherwise the newest mirror entry per sequence (the one download_from_glycoshape fetches).
    """
    freqs = {entry["iupac"]: _cluster_weights(entry["clusters"]) for key, entry in reversed(_mirror_newest_first)}
    for saved in (original_path if global_path is None else global_path).glob("*/glycoshape.json"):
        freqs[saved.parent.name] = get_cluster_frequencies(saved.parent.name)
    return freqs


def glycan_cluster_pattern(threshold = 70, mute = False, fresh = False) :
    """Categorizes glycans based on their cluster distribution patterns.
    Args:
        threshold (float): Percentage threshold for major cluster classification.
        mute (bool): If True, suppresses print output.
        fresh (bool): If True, fetches fresh data from GlycoShape.
    Returns:
        tuple: (major_clusters_list, minor_clusters_list) sorted by cluster pattern.
    """
    all_frequencies = get_all_clusters_frequency(fresh = fresh)
    major_clusters, minor_clusters = [], []
    for glycan, freqs in all_frequencies.items():
        try:
            if float(freqs[0]) >= threshold:
                major_clusters.append(glycan)
            else:
                minor_clusters.append(glycan)
        except (IndexError, ValueError):
            continue
    if not mute:
        print(f"Number of glycans with one major cluster: {len(major_clusters)}")
        print(f"Number of glycans without a major cluster: {len(minor_clusters)}")
    return major_clusters, minor_clusters


def get_sasa_table(glycan, stereo = None, my_path = None, fresh = False):
    """Calculates solvent accessible surface area (SASA) for each monosaccharide.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
    Returns:
        pd.DataFrame: Table with SASA values and statistics for each monosaccharide.
    """
    import mdtraj as md
    is_single_pdb = my_path is not None and Path(my_path).suffix != ''
    stereo = _default_stereo(glycan, stereo)
    pdb_files = [my_path] if is_single_pdb else fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    df = pd.DataFrame()
    for pdb_file in pdb_files:
        df, _ = get_annotation(glycan, pdb_file)
        if len(df) > 0:
            break
    if len(df) < 1:
        return pd.DataFrame(columns = ['Monosaccharide_id', 'Monosaccharide', 'SASA', 'Standard Deviation', 'Coefficient of Variation'])
    if not is_single_pdb:
        weights = np.array(get_cluster_frequencies(glycan, my_path = my_path)) / 100
        weights = np.tile(weights, 2) if len(weights) != len(pdb_files) else weights
        weights = [1.0] * len(pdb_files) if len(weights) != len(pdb_files) else weights
    else:
        weights = [1.0]
    residue_modifications = df.set_index('residue_number')['IUPAC'].to_dict()
    # Process each PDB file
    sasa_values = {}
    for p, pdb_file in enumerate(pdb_files):
        if not isinstance(pdb_file, tuple):
            structure = md.load_pdb(pdb_file)
        else:  # Create temporary file in a way that doesn't keep the file handle open
            fd, temp_path = tempfile.mkstemp(suffix = '.pdb')
            try:
                with os.fdopen(fd, 'w') as tmp:
                    tmp.write(df_to_pdb_content(pdb_file[0]))
                structure = md.load_pdb(temp_path)  # Load the file after closing it
            finally:
                os.unlink(temp_path)  # Always clean up the temporary file
        if is_single_pdb:
            glycan_residues = set(df['residue_number'])
            glycan_chains = set(df['chain_id']) if 'chain_id' in df.columns else {None}
            coords = structure.xyz[0]
            atoms = list(structure.topology.atoms)
            glycan_res_chains = {r.chain.index for r in structure.topology.residues if r.resSeq in glycan_residues}
            is_glycan = np.array([(a.residue.chain.chain_id in glycan_chains if glycan_chains != {None} else True) and (a.residue.resSeq in glycan_residues or (a.residue.name in NON_MONO and a.residue.chain.index in glycan_res_chains)) for a in atoms], dtype = bool)
            eligible = np.array([not (a.residue.is_water or a.residue.name in {'HOH', 'WAT', 'SOL', 'NA', 'CL', 'K', 'MG', 'CA', 'ZN'} or a.element.symbol == 'H') for a in atoms], dtype = bool)
            glycan_coords = coords[is_glycan]
            cutoff_distance = 1.0
            near = eligible & ~is_glycan & np.all((coords >= glycan_coords.min(axis = 0) - cutoff_distance - 0.01) & (coords <= glycan_coords.max(axis = 0) + cutoff_distance + 0.01), axis = 1)
            near_idx = np.flatnonzero(near)
            near[near_idx] = np.array([np.min(np.linalg.norm(glycan_coords - coords[i], axis = 1)) <= cutoff_distance for i in near_idx], dtype = bool)
            pool = np.flatnonzero(eligible & (is_glycan | near))
            pool_coords = coords[pool]
            keep = np.ones(len(pool), dtype = bool)
            for j in np.flatnonzero(~is_glycan[pool]):
                keep[j] = not (np.linalg.norm(pool_coords[:j][keep[:j]] - pool_coords[j], axis = 1) < 0.0001).any()
            keep_atom_indices = pool[keep]
            glycan_atom_indices = set(np.flatnonzero(is_glycan[keep_atom_indices]).tolist())
            structure = structure.atom_slice(keep_atom_indices)
        sasa = md.shrake_rupley(structure, mode = 'atom')
        # Group SASA by residue
        mono_sasa, modification_to_parent = {}, {}
        # First pass: identify modification groups and their parent residues
        parent_resSeq = None
        for res in structure.topology.residues:
            if res.name == 'PCX':
                # Special case: find the residue with PCho in residue_modifications
                for resSeq, resName in residue_modifications.items():
                    if 'PCho' in resName:
                        modification_to_parent[res.resSeq] = resSeq
                        break
            elif res.name not in NON_MONO:
                parent_resSeq = res.resSeq
            else:
                # If this is a modification, assign it to the last seen non-modification residue
                if parent_resSeq is not None:
                    modification_to_parent[res.resSeq] = parent_resSeq
        # Second pass: calculate SASA value
        for atom in structure.topology.atoms:
            if is_single_pdb and atom.index not in glycan_atom_indices:
                continue
            res = atom.residue
            res_seq = res.resSeq
            # If this is a modification residue, get its parent's resSeq
            if res.name in NON_MONO and res_seq in modification_to_parent:
                parent_resSeq = modification_to_parent[res_seq]
                if parent_resSeq not in mono_sasa:
                    mono_sasa[parent_resSeq] = {
                        'resName': residue_modifications.get(parent_resSeq, 'NAG'),  # Use IUPAC name if available
                        'sasa': 0
                    }
                mono_sasa[parent_resSeq]['sasa'] += sasa[0][atom.index]
                continue
            if res.name in NON_MONO:
                continue
            if res_seq not in mono_sasa:
                mono_sasa[res_seq] = {'resName': residue_modifications.get(res_seq, res.name), 'sasa': 0}
            mono_sasa[res_seq]['sasa'] += sasa[0][atom.index]  # Add SASA contribution
        pdb_file = pdb_file if isinstance(pdb_file, str) else str(p)
        sasa_values[pdb_file] = mono_sasa
    # Calculate statistics
    first_pdb = sasa_values[list(sasa_values.keys())[0]]
    stats = {resSeq: {
        'resName': first_pdb[resSeq]['resName'],
        'values': [sasa_values[pdb][resSeq]['sasa'] for pdb in sasa_values.keys()]
    } for resSeq in first_pdb}
    # Create DataFrame
    df_data = {
        'Monosaccharide_id': [], 'Monosaccharide': [],
        'SASA': [], 'Standard Deviation': [],
        'Coefficient of Variation': []
    }
    for resSeq, data in stats.items():
        values = np.array(data['values'])
        resName = data['resName']
        #if is_single_pdb and '(' not in resName:
        # continue
        df_data['Monosaccharide_id'].append(resSeq)
        df_data['Monosaccharide'].append(resName)
        if is_single_pdb:
            df_data['SASA'].append(values[0])
            df_data['Standard Deviation'].append(float('nan'))
            df_data['Coefficient of Variation'].append(float('nan'))
        else:
            mean = np.average(values, weights = weights)
            df_data['SASA'].append(mean)
            std = np.sqrt(np.average((values - mean) ** 2, weights = weights))
            df_data['Standard Deviation'].append(std)
            df_data['Coefficient of Variation'].append(std / mean if mean != 0 else 0)
    df_data['SASA'] = [val * 100 for val in df_data['SASA']]  # Convert from nm² to Å²
    df_data['Standard Deviation'] = [val * 100 for val in df_data['Standard Deviation']]
    return pd.DataFrame(df_data)


def convert_glycan_to_class(glycan):
    """Converts monosaccharides in a glycan string to abstract classes.
    Args:
        glycan (str): IUPAC glycan sequence.
    Returns:
        str: Modified glycan string with abstracted monosaccharide classes.
    """
    CLASS_NAMES = {'Hex': 'X', 'dHex': 'dX', 'HexA': 'XA', 'HexN': 'XN', 'HexNAc': 'XNAc', 'Pen': 'Pen', 'Sia': 'Sia'}
    RARE_HEX = {'Alt', 'All', 'D-All', 'Gul', 'Tal', 'Ido'}
    result = []
    for mono in re.sub(r'\([^)]*\)', ' ', stemify_glycan(glycan)).replace('[', ' [ ').replace(']', ' ] ').split():
        if mono in ['[', ']']:
            result.append(mono)
        else:
            result.append(CLASS_NAMES.get('Hex' if mono in RARE_HEX else 'Sia' if mono in Sia else map_to_basic(mono), 'Unk'))
    return ''.join(result)


def group_by_silhouette(glycan_list, mode = 'X'):
    """Groups glycans by their topological silhouette/branching pattern.
    Args:
        glycan_list (list): List of IUPAC glycan sequences.
        mode (str): 'X' for simple abstraction or 'class' for detailed classes.
    Returns:
        pd.DataFrame: DataFrame of glycans annotated with silhouette and group.
    """
    silhouettes, topo_groups = {}, {}
    for glycan in glycan_list:
        if mode == 'X':
            pattern = re.sub(r'[A-Za-z0-9]+(?:\([^\)]+\))?', 'X', glycan)
        else:
            pattern = convert_glycan_to_class(glycan)
        if pattern not in topo_groups:
            topo_groups[pattern] = len(topo_groups)
        silhouettes[glycan] = {
            'silhouette': pattern,
            'topological_group': topo_groups[pattern]
        }
    df = pd.DataFrame.from_dict(silhouettes, orient = 'index')
    df.index.name = 'glycan'
    return df.reset_index().sort_values('topological_group')


def _find_protein_linker(df, interaction_dict):
    """Find the protein residue attached to a glycan's reducing end in a protein PDB.
    Returns (res_num, res_name, atom_lines, c1_coord, first_glycan_df, min_glycan_res) or None.
    """
    pdb_path = interaction_dict.get('__pdb_path__')
    if pdb_path is None:
        return None
    glycan_residues = df[df['monosaccharide'].isin(set(map_dict.keys()))]
    if len(glycan_residues) == 0:
        return None
    min_glycan_res = glycan_residues['residue_number'].min()
    first_glycan = df[df['residue_number'] == min_glycan_res]
    c1_atoms = first_glycan[first_glycan['atom_name'] == 'C1']
    if len(c1_atoms) == 0:
        return None
    c1_coord = c1_atoms.iloc[0][['x', 'y', 'z']].values.astype(float)
    with open(pdb_path, 'r') as f:
        lines = [line for line in f.readlines() if line.startswith('ATOM')]
    for line in lines:
        if len(line) < 54:
            continue
        res_name = line[17:20].strip()
        if res_name in {'ASN', 'SER', 'THR', 'HYP'}:
            atom_name = line[12:16].strip()
            if atom_name in {'ND2', 'OG', 'OG1'}:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                if np.linalg.norm(c1_coord - np.array([x, y, z])) < 1.6:
                    return (int(line[22:26].strip()), res_name, lines, c1_coord, first_glycan, min_glycan_res)
    return None


def compute_merge_SASA_flexibility(glycan, mode = 'weighted', stereo = None, my_path = None) :
    """Merges SASA and flexibility data for a glycan structure.
    Args:
        glycan (str): IUPAC glycan sequence.
        mode (str, optional): 'standard', 'amplify', or 'weighted' for flexibility calculation.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
    Returns:
        pd.DataFrame: Combined table with SASA and flexibility (as RMSF) metrics.
    """
    import mdtraj as md
    stereo = _default_stereo(glycan, stereo)
    sasa = get_sasa_table(glycan, stereo = stereo, my_path = my_path)
    if my_path is not None and Path(my_path).suffix != '':
        df, interaction_dict = get_annotation(glycan, my_path)
        pdb_path = interaction_dict.get('__pdb_path__')
        linker = _find_protein_linker(df, interaction_dict)
        linker_res_num = linker[0] if linker else None
        linker_res_name = linker[1] if linker else None
        if linker:
            lines = linker[2]
            if linker_res_num is not None:
                linker_atoms = []
                for line in lines:
                    if len(line) >= 54 and int(line[22:26].strip()) == linker_res_num:
                        linker_atoms.append({
                            'atom_number': int(line[6:11].strip()),
                            'atom_name': line[12:16].strip(),
                            'monosaccharide': linker_res_name,
                            'chain_id': line[21:22].strip(),
                            'residue_number': linker_res_num,
                            'x': float(line[30:38]),
                            'y': float(line[38:46]),
                            'z': float(line[46:54]),
                            'occupancy': float(line[54:60]) if len(line) > 60 else 1.0,
                            'temperature_factor': float(line[60:66]) if len(line) > 66 else 0.0,
                            'element': line[76:78].strip() if len(line) > 78 else '',
                            'IUPAC': linker_res_name
                        })
                if linker_atoms:
                    linker_df = pd.DataFrame(linker_atoms)
                    df = pd.concat([df, linker_df], ignore_index = True)
                    structure = md.load_pdb(pdb_path)
                    linker_chain_id = linker_df['chain_id'].iloc[0]
                    linker_atom_indices = [atom.index for atom in structure.topology.atoms if atom.residue.resSeq == linker_res_num and atom.residue.chain.chain_id == linker_chain_id]
                    if linker_atom_indices:
                        sasa_raw = md.shrake_rupley(structure, mode = 'atom', atom_indices = linker_atom_indices)
                        linker_sasa = sum(sasa_raw[0][idx] for idx in linker_atom_indices) * 100
                        linker_sasa_row = pd.DataFrame({'Monosaccharide_id': [linker_res_num], 'Monosaccharide': [linker_res_name], 'SASA': [linker_sasa], 'Standard Deviation': [float('nan')], 'Coefficient of Variation': [float('nan')]})
                        sasa = linker_sasa_row if sasa.empty else pd.concat([sasa, linker_sasa_row], ignore_index = True)
        flexibility = df.groupby('residue_number')['temperature_factor'].mean()
        flexibility_rmsf = np.sqrt(3 * flexibility / (8 * np.pi**2))
        monosaccharides = df.drop_duplicates('residue_number').set_index('residue_number')['IUPAC']
        flex_df = pd.DataFrame({'Monosaccharide': monosaccharides, 'flexibility': flexibility_rmsf}).rename_axis('Monosaccharide_id').reset_index()
        flex_df['torsion_flexibility'] = np.nan
    else:
        pdbs = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
        if not isinstance(pdbs[0], tuple):
            flex = (inter_structure_variability_table(glycan, stereo = stereo, mode = mode, my_path = my_path)).mean()
            conversion_factor = np.sqrt(np.pi/2)  # converts mean absolute deviation to standard deviation
            flex_rmsf = {monosac: value * conversion_factor for monosac, value in flex.items()}
            flex_df = pd.DataFrame(sorted(flex_rmsf.items(), key = lambda x: x[1]), columns = ['Monosaccharide_id_Monosaccharide', 'flexibility'])
            flex_df['Monosaccharide_id'] = flex_df['Monosaccharide_id_Monosaccharide'].str.split('_').str[0].astype(int)
            flex_df['Monosaccharide'] = flex_df['Monosaccharide_id_Monosaccharide'].str.split('_', n = 1).str[1]
            torsion_flex_dict = calculate_torsion_flexibility_per_residue(glycan, mode = mode, stereo = stereo, my_path = my_path)
            flex_df['torsion_flexibility'] = flex_df['Monosaccharide_id'].map(torsion_flex_dict)
        else:
            ex_df = pdbs[0][0]
            flexibility = pd.concat([df.groupby('residue_number')['temperature_factor'].mean() for df, inty in pdbs])
            flexibility = flexibility.groupby(flexibility.index).mean()
            flexibility_rmsf = np.sqrt(3 * flexibility / (8 * np.pi**2))
            monosaccharides = ex_df.drop_duplicates('residue_number').set_index('residue_number')['IUPAC']
            flex_df = pd.DataFrame({'Monosaccharide': monosaccharides, 'flexibility': flexibility_rmsf}).rename_axis('Monosaccharide_id').reset_index()
            flex_df['torsion_flexibility'] = np.nan
    if sasa.empty:
        return flex_df
    merged = pd.merge(sasa, flex_df[['Monosaccharide_id', 'flexibility', 'torsion_flexibility']], on = 'Monosaccharide_id', how = 'outer')
    mask = merged['Monosaccharide'].isna()
    if mask.any():
        linker_info = flex_df[flex_df['Monosaccharide_id'].isin(merged.loc[mask, 'Monosaccharide_id'])][['Monosaccharide_id', 'Monosaccharide']]
        merged.loc[mask, 'Monosaccharide'] = merged.loc[mask, 'Monosaccharide_id'].map(linker_info.set_index('Monosaccharide_id')['Monosaccharide'])
    return merged


def compute_merge_SASA_flexibility_OH(glycan, mode = 'weighted', stereo = None, my_path = None):
    """Merges SASA, flexibility, and OH orientation data for a glycan structure."""
    stereo = _default_stereo(glycan, stereo)
    merged_df = compute_merge_SASA_flexibility(glycan, mode = mode, stereo = stereo, my_path = my_path)
    if merged_df.empty:
        return merged_df
    try:
        analysis = get_functional_group_analysis(glycan, stereo = stereo, my_path = my_path)
        if 'error' not in analysis:
            oh_groups = analysis['functional_groups']['oh_groups']
            residue_angles = analysis['residue_angles']
            residue_oh = {}
            for oh in oh_groups:
                res_id = oh['residue']
                if res_id not in residue_oh:
                    residue_oh[res_id] = {'equatorial_oh': 0, 'axial_oh': 0, 'parallel_oh_pairs': 0, 'perpendicular_oh_pairs': 0}
                if oh.get('equatorial', False):
                    residue_oh[res_id]['equatorial_oh'] += 1
                if oh.get('axial', False):
                    residue_oh[res_id]['axial_oh'] += 1
            # Calculate pair counts per residue
            for res_id, angles in residue_angles.items():
                if res_id in residue_oh:
                    residue_oh[res_id]['parallel_oh_pairs'] = sum(1 for angle in angles if angle < 30 or angle > 150)
                    residue_oh[res_id]['perpendicular_oh_pairs'] = sum(1 for angle in angles if 60 < angle < 120)
            oh_data = []
            for _, row in merged_df.iterrows():
                res_id = row['Monosaccharide_id']
                if res_id in residue_oh:
                    oh_data.append(residue_oh[res_id])
                else:
                    oh_data.append({'equatorial_oh': 0, 'axial_oh': 0, 'parallel_oh_pairs': 0, 'perpendicular_oh_pairs': 0})
            for key in ['equatorial_oh', 'axial_oh', 'parallel_oh_pairs', 'perpendicular_oh_pairs']:
                merged_df[key] = [d[key] for d in oh_data]
    except:
        merged_df['equatorial_oh'] = 0
        merged_df['axial_oh'] = 0
        merged_df['parallel_oh_pairs'] = 0
        merged_df['perpendicular_oh_pairs'] = 0
    return merged_df


def map_data_to_graph(computed_df, interaction_dict, ring_conf_df = None, torsion_df = None):
    """Creates a NetworkX graph with node-level structural data including OH orientations."""
    edges = {(int(k.split('_')[0]), int(v.split('_')[0])) for k, values in interaction_dict.items() if isinstance(values, (list, tuple, set)) for v in values if k.split('_')[0] != v.split('_')[0]}
    G = nx.Graph()
    G.add_edges_from(edges)
    ring_conf_map = {}
    if ring_conf_df is not None:
        for _, row in ring_conf_df.iterrows():
            ring_conf_map[row['residue']] = {
                'Q': row['Q'],
                'theta': row['theta'],
                'conformation': row['conformation']
            }
    torsion_map = {}
    if torsion_df is not None:
        for _, row in torsion_df.iterrows():
            res_nums = [match.group() for match in re.finditer(r'(\d+)(?=_)', row['linkage'])]
            if len(res_nums) < 2:
                continue
            edge_key = tuple(sorted([int(res_nums[0]), int(res_nums[1])]))
            torsion_map[edge_key] = {
                'phi_angle': row['phi'],
                'psi_angle': row['psi'],
                'omega_angle': row['omega']
            }
    for _, row in computed_df.iterrows():
        node_id = row['Monosaccharide_id']
        attrs = {}
        attrs['Monosaccharide'] = row.get('Monosaccharide', node_id)
        for col in ['SASA', 'flexibility', 'torsion_flexibility', 'equatorial_oh', 'axial_oh', 'parallel_oh_pairs', 'perpendicular_oh_pairs']:
            if col in row:
                attrs[col] = row[col]
        if ring_conf_map and node_id in ring_conf_map:
            attrs.update(ring_conf_map[node_id])
        G.add_node(node_id, **attrs)
    for edge_key, torsion_data in torsion_map.items():
        if edge_key in G.edges():
            nx.set_edge_attributes(G, {edge_key: torsion_data})
    return G


def remove_and_concatenate_labels(graph):
    """Processes a graph by removing odd-indexed nodes and concatenating labels.
    Args:
        graph (nx.Graph): NetworkX graph object.
    Returns:
        nx.Graph: Modified graph with simplified structure.
    """
    graph = graph.copy()
    nodes_to_remove = []  # List to store nodes that need to be removed
    # Iterate through nodes in sorted order to ensure proper handling
    for node in sorted(graph.nodes):
        if node % 2 == 1:
            # When removing a node, look for who points TO it and where it points TO
            predecessors = list(graph.predecessors(node))
            successors = list(graph.successors(node))
            # Connect each node that pointed to this one to each node this one pointed to
            for pred in predecessors:
                for succ in successors:
                    graph.add_edge(pred, succ)
            # Handle label concatenation
            predecessor = node - 1
            if predecessor in graph.nodes:
                pred_label = graph.nodes[predecessor].get("string_labels", "")
                current_label = graph.nodes[node].get("string_labels", "")
                graph.nodes[predecessor]["string_labels"] = f"{pred_label}({current_label})"
            nodes_to_remove.append(node)
    # Remove the odd-indexed nodes after processing
    graph.remove_nodes_from(nodes_to_remove)
    return graph


def trim_gcontact(G_contact):
    """Removes the -R terminal node (ROH, usually node 1) from glycontact graph and connects its neighbors.
    Args:
        G_contact (nx.Graph): Glycontact graph.
    Returns:
        None: Modifies graph in-place.
    """
    # Remove the node which corresponds to -R, absent from G_work, wherever the PDB numbered it
    for node in [n for n, attrs in G_contact.nodes(data = True) if attrs.get("Monosaccharide") in {"-R", "ROH"}]:
        neighbors = list(G_contact.neighbors(node))  # Get the neighbors of the -R node
        if len(neighbors) > 1:  # If the -R node has more than one neighbor
            for i in range(len(neighbors)):
                for j in range(i + 1, len(neighbors)):
                    G_contact.add_edge(neighbors[i], neighbors[j])  # Add edge between neighbors
        G_contact.remove_node(node)  # Remove the -R node


def compare_graphs_with_attributes(G_contact, G_work):
    """Performs attribute-aware isomorphism check between two glycan graphs.
    Args:
        G_contact (nx.Graph): Glycontact graph.
        G_work (nx.Graph): Glycowork graph.
    Returns:
        dict: Mapping between node indices or empty dict if not isomorphic.
    """
    # Define a custom node matcher
    def node_match(node_attrs1, node_attrs2):
        # Ensure 'string_labels' in G is part of 'Monosaccharide' in G2
        return (
                'string_labels' in node_attrs1 and 'Monosaccharide' in node_attrs2
                and node_attrs1['string_labels'] in node_attrs2['Monosaccharide']
        )
    # Create an isomorphism matcher with the custom node matcher
    matcher = nx.isomorphism.GraphMatcher(G_work.to_undirected(), G_contact, node_match = node_match)
    mapping_dict = {} # format= gcontact_index: gwork_index
    if matcher.is_isomorphic():  # Check if the graphs are isomorphic
        # Extract the mapping of nodes
        mapping = matcher.mapping
        for node_g, node_g2 in mapping.items():
            mapping_dict[node_g2] = node_g
    else:
        print("The graphs are not isomorphic with the given attribute constraints.")
    return mapping_dict


def create_glycontact_annotated_graph(glycan: str, mapping_dict, g_contact, libr = None) -> nx.Graph:
    """Creates a glycowork graph annotated with glycontact structural data.
    Args:
        glycan (str): IUPAC glycan sequence.
        mapping_dict (dict): Node mapping from compare_graphs_with_attributes.
        g_contact (nx.Graph): Glycontact graph with structural attributes.
        libr (dict, optional): Custom library for glycan_to_nxGraph.
    Returns:
        nx.Graph: Annotated glycowork graph with combined information.
    """
    glycowork_graph = glycan_to_nxGraph(glycan, libr = libr).copy()
    original_labels = {node: data.get('labels', None) for node, data in glycowork_graph.nodes(data = True)}
    node_attributes = {node: g_contact.nodes[node] for node in g_contact.nodes}
    # Map attributes to the glycowork graph nodes
    flex_attribute_mapping = {
        mapping_dict[gcontact_node]: attributes
        for gcontact_node, attributes in node_attributes.items()
        if gcontact_node in mapping_dict
    }
    # Assign the mapped attributes to the glycowork graph
    nx.set_node_attributes(glycowork_graph, flex_attribute_mapping)
    for node, label in original_labels.items():
        if label is not None:
            glycowork_graph.nodes[node]['labels'] = label
    # Map torsion angles to linkage nodes
    edge_attributes = nx.get_edge_attributes(g_contact, 'phi_angle')
    for (u, v), phi in edge_attributes.items():
        # Find the linkage node between these monosaccharides in glycowork_graph
        if u not in mapping_dict or v not in mapping_dict:
            continue
        u_mapped = mapping_dict[u]
        v_mapped = mapping_dict[v]
        # Find the node that represents the linkage between u_mapped and v_mapped
        linkage_node = min(u_mapped, v_mapped) + 1
        if linkage_node not in glycowork_graph:
            continue
        glycowork_graph.nodes[linkage_node].update({
            'phi_angle': g_contact[u][v]['phi_angle'],
            'psi_angle': g_contact[u][v]['psi_angle'],
            'omega_angle': g_contact[u][v]['omega_angle']
        })
    return glycowork_graph


def get_structure_graph(glycan, stereo = None, libr = None, example_path = None, sasa_flex_path = None, my_path = None, skip_sasa = False):
    """Creates a complete annotated structure graph for a glycan.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        libr (dict, optional): Custom library for glycan_to_nxGraph.
        example_path (str, optional): Path to a specific PDB, used for torsion angles and conformations.
        sasa_flex_path (str, optional): Path to a specific PDB, used for SASA/flexibility.
        my_path (Path, optional): Custom path to PDB folder
        skip_sasa (bool, optional): Whether to skip SASA/flexibility calculation
    Returns:
        nx.Graph: Fully annotated structure graph with all available properties.
    """
    glycan = canonicalize_iupac(glycan)
    stereo = _default_stereo(glycan, stereo)
    if not skip_sasa:
        sasa_flex_path = sasa_flex_path if sasa_flex_path else my_path
        merged = compute_merge_SASA_flexibility_OH(glycan, mode = 'weighted', stereo = stereo, my_path = sasa_flex_path)
    example = example_path if example_path is not None else get_example_pdb(glycan, stereo = stereo, my_path = my_path)
    res, datadict = get_annotation(glycan, example, threshold = [3.5, 4.0])
    if len(res) == 0:
        if skip_sasa:
            return None
        raise ValueError(f"Could not annotate {example} as {glycan}: its residues or linkages do not match the sequence")
    if skip_sasa:
        iupac_map = res.drop_duplicates('residue_number').set_index('residue_number')['IUPAC']
        merged = pd.DataFrame({
            'Monosaccharide_id': iupac_map.index,
            'Monosaccharide': iupac_map.values,
            'SASA': 1.0,
            'flexibility': 0.0,
            'torsion_flexibility': 0.0,
        })
    ring_conf = get_ring_conformations(res)
    torsion_angles = get_glycosidic_torsions(res, datadict)
    G_contact = map_data_to_graph(merged, datadict, ring_conf_df = ring_conf, torsion_df = torsion_angles)
    G_work = glycan_to_nxGraph(glycan)
    G_work = remove_and_concatenate_labels(G_work)
    trim_gcontact(G_contact)
    m_dict = compare_graphs_with_attributes(G_contact, G_work)
    if not m_dict:
        raise ValueError(f"Could not map the structure onto {glycan}")
    return create_glycontact_annotated_graph(glycan, mapping_dict = m_dict, g_contact = G_contact, libr = libr)


def get_motif_conformation(glycan, motif,
                           attributes = ['SASA', 'flexibility', 'torsion_flexibility', 'conformation', 'phi_angle',
                                         'psi_angle', 'omega_angle'], regex = False, stereo = None, my_path = None):
    """Reads 3D properties off exactly those residues and linkages that a motif occupies.
    Args:
        glycan (str or nx.Graph): IUPAC glycan sequence, or an annotated graph from get_structure_graph
        motif (str): IUPAC motif, glycowork motif name (e.g. 'Internal_LewisX'), or glyco-regular expression
        attributes (list): Node attributes to read out; ones a node does not carry come back as None
        regex (bool): If True, motif is interpreted as a glyco-regular expression
        stereo (str, optional): specification of whether reducing end alpha or beta is desired
        my_path (Path, optional): custom path to PDB folder
    Returns:
        pd.DataFrame: One row per node per motif occurrence, with occurrence index, node id, label, and attributes
    """
    G = glycan if isinstance(glycan, nx.Graph) else get_structure_graph(glycan, stereo = stereo, my_path = my_path)
    if regex:
        matches = trace_matches([compile_component(p) for p in preprocess_pattern(motif)], G)
    else:
        motif, termini_list = (hit[0], hit[1]) if (hit := resolve_motif_name(motif)) is not None else (
            canonicalize_iupac(motif), [])
        matches = subgraph_isomorphism(G, motif, termini_list = termini_list, return_matches = True)[1]
    rows = []
    for i, match in enumerate(matches):
        for node in sorted(match):
            rows.append({'occurrence': i, 'node': node, 'label': G.nodes[node].get('string_labels', ''),
                         **{a: G.nodes[node].get(a) for a in attributes}})
    return pd.DataFrame(rows)


def check_graph_content(G):
    """Prints node and edge information from a graph for inspection.
    Args:
        G (nx.Graph): NetworkX graph object.
    Returns:
        None: Prints information to console.
    """
    print("Graph Nodes and Their Attributes:")
    for node, attrs in G.nodes(data = True):
        print(f"Node {node}: {attrs}")
    print("\nGraph Edges:")
    for edge in G.edges():
        print(edge)


def extract_glycan_coords(pdb_filepath, residue_ids = None, main_chain_only = False):
    """Extracts coordinates of glycan residues from a PDB file.
    Args:
        pdb_filepath (str): Path to PDB file.
        residue_ids (list, optional): List of residue numbers to extract.
        main_chain_only (bool): If True, extracts only main chain atoms.
    Returns:
        tuple: (coordinates_array, atom_labels).
    """
    df = extract_3D_coordinates(pdb_filepath) if not isinstance(pdb_filepath, pd.DataFrame) else pdb_filepath
    if residue_ids:
        df = df[df['residue_number'].isin(residue_ids)]
    # Get common atoms present in most glycans
    if main_chain_only:
        common_atoms = {'C1', 'C2', 'C3', 'C4', 'C5', 'O5'}
        df = df[df['atom_name'].isin(common_atoms)]
    else:
        df = df[~df['atom_name'].str.startswith('H')]
    coords = df[['x', 'y', 'z']].to_numpy()
    residue_numbers = df['residue_number'].values
    monosaccharides = df['monosaccharide'].values
    atom_names = df['atom_name'].values
    atom_labels = [f"{r}_{m}_{a}" for r, m, a in zip(residue_numbers, monosaccharides, atom_names)]
    return coords, atom_labels


def calculate_torsion_angle(coords: List[List[float]]) -> float:
    """Calculate torsion angle from 4 xyz coordinates.
    Args:
      coords (list): List of 4 [x,y,z] coordinates
    Returns:
      float: Torsion angle in degrees
    """
    p = [np.array(p, dtype = float) for p in coords]
    v = [p[1] - p[0], p[2] - p[1], p[3] - p[2]]
    n1, n2 = np.cross(v[0], v[1]), np.cross(v[1], v[2])
    n1 /= np.linalg.norm(n1)
    n2 /= np.linalg.norm(n2)
    return np.degrees(np.arctan2(
        np.dot(np.cross(n1, n2), v[1] / np.linalg.norm(v[1])),
        np.dot(n1, n2)
    ))


def _series(name):
    """Whether a residue name is the D or the L enantiomer, from its prefix, else from glycowork's default for that sugar.
    ENANTIOMER is keyed by bare skeletons, so a derived name is cut back to the longest prefix the table knows: IdoA2S to Ido (L), GlcNAc to Glc (D)."""
    from glycowork.motif.smiles import ENANTIOMER
    m = re.search(r'(?:^|-)([DL])-', name)
    if m:
        return m.group(1)
    base = re.sub(r'^[DL]-', '', name)
    return next((ENANTIOMER[base[:k]] for k in range(len(base), 0, -1) if base[:k] in ENANTIOMER), 'D')


def _linkage_atoms(xyz, donor_res, acceptor_res, pos):
    """Reads a donor's anomeric carbon and ring oxygen off the geometry of a linkage, which holds for furanoses (ring O4) and ketoses (anomeric C2) that residue names misplace.
    Args:
        xyz (dict): Coordinates keyed by (residue_number, atom_name).
        donor_res (int): Residue number of the donor.
        acceptor_res (int): Residue number of the acceptor.
        pos (int): Linked position on the acceptor.
    Returns:
        tuple: (ring oxygen name, anomeric carbon name), or (None, None) if no donor C1 or C2 lies within 2 Å of the acceptor's O{pos}.
    """
    o = xyz.get((acceptor_res, f'O{pos}'))
    donor = {name: coord for (res, name), coord in xyz.items() if res == donor_res and name[0] in 'CO'}
    dist = {c: np.linalg.norm(donor[c] - o) for c in ('C1', 'C2') if c in donor and o is not None}
    if not dist or min(dist.values()) > 2.0:
        return None, None
    c = min(dist, key = dist.get)
    ring_o = [n for n, p in donor.items() if n[0] == 'O' and np.linalg.norm(p - donor[c]) < 1.7 and any(m[0] == 'C' and m != c and np.linalg.norm(donor[m] - p) < 1.7 for m in donor)]
    return (ring_o[0] if ring_o else None), c


def get_glycosidic_torsions(df_or_glycan, interaction_dict_or_pdb_path = None):
    """Calculate phi/psi/omega torsion angles for all glycosidic linkages in structure.
    Args:
      df_or_glycan: Either a pd.DataFrame with PDB atomic coordinates OR a glycan string (IUPAC)
      interaction_dict_or_pdb_path: Either a dict of glycosidic linkages OR a PDB file path (when first arg is glycan)
    Returns:
      pd.DataFrame: Phi/psi angles for each linkage
    """
    if isinstance(df_or_glycan, str):
        glycan = df_or_glycan
        pdb_path = interaction_dict_or_pdb_path
        if pdb_path is None:
            raise ValueError("When providing glycan as string, pdb_path must be provided")
        df, interaction_dict = get_annotation(glycan, pdb_path)
    else:
        df = df_or_glycan
        interaction_dict = interaction_dict_or_pdb_path
    if isinstance(interaction_dict, tuple):
        return pd.DataFrame()
    results = []
    linker = _find_protein_linker(df, interaction_dict)
    if linker:
        res_num, res_name, lines, c1_coord, first_glycan, min_glycan_res = linker
        linker_res_lines = [l for l in lines if len(l) >= 54 and int(l[22:26].strip()) == res_num]
        atoms = {}
        for lline in linker_res_lines:
            latom = lline[12:16].strip()
            if latom in {'CA', 'CB', 'CG', 'ND2', 'OG', 'OG1'}:
                atoms[latom] = np.array([float(lline[30:38]), float(lline[38:46]), float(lline[46:54])])
        if len(atoms) >= 3:
            o5_coord = first_glycan[first_glycan['atom_name'] == 'O5'].iloc[0][['x', 'y', 'z']].values.astype(float)
            if res_name == 'ASN' and all(k in atoms for k in ['CA', 'CB', 'CG', 'ND2']):
                coords_phi = [o5_coord, c1_coord, atoms['ND2'], atoms['CG']]
                coords_psi = [c1_coord, atoms['ND2'], atoms['CG'], atoms['CB']]
            elif all(k in atoms for k in ['CA', 'CB']) and ('OG' in atoms or 'OG1' in atoms):
                og = atoms.get('OG', atoms.get('OG1'))
                coords_phi = [o5_coord, c1_coord, og, atoms['CB']]
                coords_psi = [c1_coord, og, atoms['CB'], atoms['CA']]
            else:
                coords_phi = None
            if coords_phi:
                results.append({'linkage': f"{res_name}{res_num}-{min_glycan_res}_{first_glycan['monosaccharide'].iloc[0]}",
                                'phi': round(calculate_torsion_angle(coords_phi), 2),
                                'psi': round(calculate_torsion_angle(coords_psi), 2),
                                'omega': np.nan, 'anomeric_form': 'linker', 'position': 0})
    xyz = {}
    for key, coord in zip(zip(df['residue_number'], df['atom_name']), df[['x', 'y', 'z']].to_numpy(dtype = float)):
        xyz.setdefault(key, coord)
    first_mono = df.drop_duplicates('residue_number').set_index('residue_number')['monosaccharide'].to_dict()
    for donor_key, linkage_info in interaction_dict.items():
        if donor_key == '__pdb_path__':
            continue
        if not any('_(' in link for link in linkage_info):
            continue
        linkage_str = linkage_info[0]
        match = re.match(r'\d+_\(([\w])(\d+)-(\d+)\)', linkage_str)
        if not match:
            continue
        aform, pos = match.group(1), int(match.group(3))
        donor_res = int(donor_key.split('_')[0])
        acceptor_id = interaction_dict[linkage_str][0]
        acceptor_res = int(acceptor_id.split('_')[0])
        if first_mono[acceptor_res] == 'ROH':
            continue
        o5_name, c1_name = _linkage_atoms(xyz, donor_res, acceptor_res, pos)
        # Name-based fallback when the geometry does not show a linkage
        if o5_name is None:
            if any(mono in donor_key for mono in {'SIA', 'NGC', '0KN'}) or map_dict.get(donor_key.split('_', 1)[1], '').startswith(('Neu', 'Kdn', 'Kdo')):
                o5_name = 'O6'  # In sialic acid, O5 is actually O6
                c1_name = 'C2'  # Use C2 instead of C1 for sialic acid
            elif any(mono in donor_key for mono in {'FRU', '1CU', '0CU', '4CD', '1CD'}):
                o5_name = 'O5'
                c1_name = 'C2'
            else:
                o5_name = 'O5'
                c1_name = 'C1'  # Normal C1 for other residues
        has_c6 = (acceptor_res, 'C6') in xyz
        next_c = pos + 1 if (pos < 6 and has_c6) or (pos < 5 and not has_c6) else pos - 1
        backbone = [xyz.get(k) for k in ((donor_res, o5_name), (donor_res, c1_name), (acceptor_res, f'O{pos}'), (acceptor_res, f'C{pos}'), (acceptor_res, f'C{next_c}'))]
        if any(p is None for p in backbone):  # an experimental structure may leave an atom unmodelled, which costs this linkage and not every other linkage of the structure
            continue
        coords_phi, coords_psi = backbone[:4], backbone[1:]
        # Calculate omega angle for 1/2-6 linkages
        if pos == 6:
            coords_omega = [coords_phi[2], coords_phi[3], xyz[(acceptor_res, 'C5')], xyz[(acceptor_res, 'O5')]] if (acceptor_res, 'C5') in xyz and (acceptor_res, 'O5') in xyz else []
        else:
            coords_omega = []
        results.append({
            'linkage': f"{donor_key}-{acceptor_id}",
            'phi': round(calculate_torsion_angle(coords_phi), 2),
            'psi': round(calculate_torsion_angle(coords_psi), 2),
            'omega': round(calculate_torsion_angle(coords_omega), 2) if coords_omega else np.nan,
            'anomeric_form': aform,
            'position': pos
        })
    return pd.DataFrame(results)


@rescue_glycans
def get_linkage_conformations(glycan, stereo = None, my_path = None, fresh = False):
    """Summarizes the glycosidic torsions of each linkage across all conformer clusters, weighted by cluster population.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
    Returns:
        pd.DataFrame: One row per linkage with the population-weighted circular mean and circular standard deviation of phi/psi/omega (degrees) and, for linkages to O6, the gg/gt/tg rotamer populations of omega (O5-C5-C6-O6).
    """
    stereo = _default_stereo(glycan, stereo)
    pdbs = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    weights = np.array(get_cluster_frequencies(glycan, my_path = my_path), dtype = float)
    weights = weights if len(weights) == len(pdbs) else np.ones(len(pdbs))
    tables = []
    for pdb, w in zip(pdbs, weights):
        df, int_dict = get_annotation(glycan, pdb, threshold = 3.5)
        torsions = get_glycosidic_torsions(df, int_dict) if len(df) > 0 else pd.DataFrame()
        if len(torsions) > 0:
            tables.append(torsions.assign(weight = w))
    if not tables:
        return pd.DataFrame()
    rows = []
    for linkage, group in pd.concat(tables, ignore_index = True).groupby('linkage', sort = False):
        row = {'linkage': linkage, 'n_conformers': len(group)}
        for col in ['phi', 'psi', 'omega']:
            valid = group.dropna(subset = [col])
            if len(valid) == 0:
                row[f'{col}_mean'], row[f'{col}_sd'] = np.nan, np.nan
                continue
            rad, w = np.radians(valid[col].to_numpy(dtype = float)), valid['weight'].to_numpy(dtype = float)
            C, S = np.average(np.cos(rad), weights = w), np.average(np.sin(rad), weights = w)
            R = min(np.hypot(C, S), 1.0)
            row[f'{col}_mean'] = round(float(np.degrees(np.arctan2(S, C))), 2)
            row[f'{col}_sd'] = round(float(np.degrees(np.sqrt(-2 * np.log(R)))), 2) if R > 0 else 180.0
        omega, w = group['omega'].to_numpy(dtype = float), group['weight'].to_numpy(dtype = float)
        valid = ~np.isnan(omega)
        rotamer = np.where((omega > -120) & (omega <= 0), 'gg', np.where((omega > 0) & (omega <= 120), 'gt', 'tg'))
        for rot in ['gg', 'gt', 'tg']:
            row[rot] = round(float(w[valid & (rotamer == rot)].sum() / w[valid].sum()),
                             3) if valid.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def calculate_ring_pucker(df: pd.DataFrame, residue_number: int) -> Dict:
    """Calculate ring puckering parameters for a monosaccharide using the Cremer-Pople method.
    Args:
      df (pd.DataFrame): DataFrame with PDB coordinates
      residue_number (int): Residue number to analyze
    Returns:
      dict: Dictionary with puckering parameters
    """
    residue = df[df['residue_number'] == residue_number]
    mono_type = residue['monosaccharide'].iloc[0]
    # Get ring atoms based on monosaccharide type
    iupac_type = residue['IUPAC'].iloc[0]
    base_type = iupac_type.split('(')[0]
    is_furanose = base_type.endswith('f')
    is_sialic = any(x in iupac_type for x in {'Neu', 'Kdn'}) or (not is_furanose and (base_type.startswith('Kdo') or any(x in base_type for x in {'Fru', 'Psi', 'Tag', 'Sor'})))
    if is_sialic:  # 6-membered rings closed from C2 to O6: 9-carbon sialic acids, Kdo, and ketohexopyranoses
        ring_atoms = ['C2', 'C3', 'C4', 'C5', 'C6', 'O6']
    elif is_furanose and any(x in base_type for x in {'Fru', 'Psi', 'Tag', 'Sor', 'Kdo'}):  # 2-keto furanoses
        ring_atoms = ['C2', 'C3', 'C4', 'C5', 'O5']
    elif is_furanose:  # 5-membered furanose rings
        ring_atoms = ['C1', 'C2', 'C3', 'C4', 'O4']
    else:  # Standard 6-membered pyranose rings
        ring_atoms = ['C1', 'C2', 'C3', 'C4', 'C5', 'O5']
    # Extract coordinates of ring atoms
    ring = residue.drop_duplicates('atom_name').set_index('atom_name')
    missing = [atom for atom in ring_atoms if atom not in ring.index]
    if missing:
        raise ValueError(f"Missing ring atom {missing[0]} in residue {residue_number}")
    coords = ring.loc[ring_atoms, ['x', 'y', 'z']].to_numpy(dtype = float)
    # Calculate geometrical center
    center = np.mean(coords, axis = 0)
    n = len(ring_atoms)
    # Define normal vector to mean plane
    z_vector = np.cross(coords - center, np.roll(coords, -1, axis = 0) - center).sum(axis = 0)
    z_vector /= np.linalg.norm(z_vector)
    # Calculate puckering coordinates
    zj = np.array([np.dot(coord - center, z_vector) for coord in coords])
    # Calculate puckering amplitudes
    qm = np.zeros(n // 2)
    phi = np.zeros(n // 2)
    for m in range(n // 2):
        order = m + 1
        qm_sin, qm_cos = 0, 0
        for j in range(n):
            angle = 2 * np.pi * order * j / n
            qm_sin += zj[j] * np.sin(angle)
            qm_cos += zj[j] * np.cos(angle)
        if order == 1:
            qm[m] = 0.0
        elif n % 2 == 0 and order == n // 2:
            qm[m] = np.sqrt(1 / n) * qm_cos
        else:
            qm[m] = np.sqrt(2 / n) * np.sqrt(qm_sin ** 2 + qm_cos ** 2)
        phi[m] = np.degrees(np.arctan2(qm_sin, qm_cos)) % 360
    Q = np.sqrt(np.sum(qm ** 2))
    conformation = "Unknown"
    # Phase angle θ
    if is_furanose:  # For 5-membered rings, there are only two puckering parameters (q2 and φ2)
        q2 = qm[1]  # order-2 amplitude (the furanose puckering coordinate)
        # For furanoses, use φ2 to determine conformation
        theta = phi[1]
        # Envelope and twist conformations for furanoses
        if q2 < 0.1:  # Almost planar
            conformation = "Planar"
        else:  # Determine envelope or twist based on the phase angle
            # Ten envelopes at multiples of 36° and ten twists halfway between them; the atom above the ring stands before the letter and the one below it after
            a = [atom[1] if atom[0] == 'C' else 'O' for atom in ring_atoms]
            shapes = [f"E{a[0]}", f"{a[4]}T{a[0]}", f"{a[4]}E", f"{a[4]}T{a[3]}", f"E{a[3]}", f"{a[2]}T{a[3]}", f"{a[2]}E", f"{a[2]}T{a[1]}", f"E{a[1]}", f"{a[0]}T{a[1]}",
                      f"{a[0]}E", f"{a[0]}T{a[4]}", f"E{a[4]}", f"{a[3]}T{a[4]}", f"{a[3]}E", f"{a[3]}T{a[2]}", f"E{a[2]}", f"{a[1]}T{a[2]}", f"{a[1]}E", f"{a[1]}T{a[0]}"]
            conformation = shapes[round(theta / 18) % 20]
    else:
        # Pyranoses and sialic acid rings are both 6-membered, so theta = arccos(q3/Q)
        theta = np.degrees(np.arccos(np.clip(qm[2] / Q, -1, 1))) if Q > 0 else 0.0
        phi_main = phi[1]  # Main pseudorotational angle
        if is_sialic:
            if theta < 30:  # C5 above the ring and C2 below it, the less common inverted chair
                conformation = "5C2"
            elif theta > 150:
                conformation = "2C5"  # Sialic acids typically prefer a 2C5 chair conformation
            else:
                conformation = ["B2,5", "4S2", "4,OB", "OS3", "B3,6", "2S6", "2,5B", "2S4", "B4,O", "3SO", "3,6B", "6S2"][round(phi_main / 30) % 12]
        elif theta < 45:  # The ring as it is: the natural chair of an L-sugar is its mirror image, 1C4
            conformation = "4C1"
        elif theta > 135:
            conformation = "1C4"
        else:
            # Boats at multiples of 60° and skew-boats halfway between them; the atoms above the ring stand before the letter and those below it after
            conformation = ["B1,4", "3S1", "3,OB", "OS2", "B2,5", "1S5", "1,4B", "1S3", "B3,O", "2SO", "2,5B", "5S1"][round(phi_main / 30) % 12]
    return {
        'residue': residue_number,
        'monosaccharide': mono_type,
        'Q': round(Q, 3),
        'theta': round(theta, 2),
        'phi': [round(p, 2) for p in phi],
        'conformation': conformation
    }


def get_ring_conformations(df: pd.DataFrame, exclude_types: List[str] = ['ROH', 'MEX', 'PCX', 'SO3', 'ACX']) -> pd.DataFrame:
    """Analyze ring conformations for all residues in structure.
    Args:
      df (pd.DataFrame): DataFrame with PDB coordinates
      exclude_types (list): List of residue types to exclude
    Returns:
      pd.DataFrame: DataFrame with ring parameters for each residue
    """
    if len(df) < 1:
        return pd.DataFrame(columns = ['residue', 'monosaccharide', 'Q', 'theta', 'phi', 'conformation'])
    results = []
    residues = df.groupby('residue_number')['monosaccharide'].first()
    for res_num, mono_type in residues.items():
        if mono_type in exclude_types:
            continue
        try:
            pucker = calculate_ring_pucker(df, res_num)
            results.append(pucker)
        except ValueError as e:
            print(f"Warning: {str(e)}")
            continue
    return pd.DataFrame(results)


def df_to_pdb_content(df):
    """Convert a DataFrame containing PDB-like data to PDB file content.
    Args:
      df: DataFrame with columns matching PDB HETATM/ATOM format
    Returns:
      String containing PDB-formatted content
    """
    pdb_lines = [
        "HEADER    GLYCAN STRUCTURE                        " + datetime.datetime.now().strftime("%d-%b-%y").upper(),
        "TITLE     GLYCAN GENERATED FROM DATAFRAME",
        "REMARK    GENERATED BY DF_TO_PDB_CONTENT FUNCTION"
    ]
    record_type = "ATOM"
    if len(df) < 1:
        return "\n".join(pdb_lines + ["END"])
    df = df.copy()
    if 'element' not in df.columns:
        df['element'] = df['atom_name'].str.lstrip('0123456789').str[0]
    else:
        df['element'] = df['element'].fillna(df['atom_name'].str.lstrip('0123456789').str[0])
    df['element'] = df['element'].astype(str)
    for row in df.itertuples(index = False):
        # Format each field according to PDB format
        line = f"{record_type:<6s}{row.atom_number:>5d} {row.atom_name if len(row.atom_name) > 3 else ' ' + row.atom_name:<4s} {row.monosaccharide:<4s}X{row.residue_number:>4d}    "
        line += f"{row.x:>8.3f}{row.y:>8.3f}{row.z:>8.3f}{row.occupancy:>6.2f}{row.temperature_factor:>6.2f}      SYST {row.element:<2s}"
        pdb_lines.append(line)
        last_atom_number = row.atom_number
        last_residue_name = row.monosaccharide
        last_residue_number = row.residue_number
    # Add END record
    pdb_lines.append(f"TER    {last_atom_number + 1}      {last_residue_name} X   {last_residue_number}")
    pdb_lines.append("END")
    # Join lines with newlines
    return "\n".join(pdb_lines)


def extract_functional_groups(df):
    """Extracts hydroxyl (-OH) and C-H group coordinates and orientations from PDB coordinates."""
    oh_groups, ch_groups = [], []
    for res_num, residue_df in df.groupby('residue_number', sort = False):
        mono_type = residue_df['IUPAC'].iloc[0] if 'IUPAC' in residue_df.columns else residue_df['monosaccharide'].iloc[0]
        if any(x in mono_type for x in ['ROH', 'MEX', 'PCX', 'SO3', 'ACX']):
            continue
        atom_coords = residue_df[['x', 'y', 'z']].to_numpy(dtype = float)
        first_atom = {}
        for i, name in enumerate(residue_df['atom_name']):
            first_atom.setdefault(name, i)
        carbons = atom_coords[(residue_df['element'] == 'C').to_numpy()]
        for c_name, c_coord, element in zip(residue_df['atom_name'], atom_coords, residue_df['element']):
            if element != 'C':
                continue
            o_name = f"O{c_name[1:]}" if len(c_name) > 1 and c_name[1:].isdigit() else f"O{c_name[-1]}"
            if o_name in first_atom:
                o_coord = atom_coords[first_atom[o_name]]
                oh_vector = o_coord - c_coord
                oh_length = np.linalg.norm(oh_vector)
                if oh_length > 0 and (np.linalg.norm(carbons - o_coord, axis = 1) < 1.7).sum() < 2:  # an oxygen between two carbons of its residue closes a ring and is no substituent
                    oh_unit = oh_vector / oh_length
                    oh_groups.append({
                        'residue': res_num,
                        'monosaccharide': mono_type,
                        'carbon_atom': c_name,
                        'oxygen_atom': o_name,
                        'carbon_coord': c_coord,
                        'oxygen_coord': o_coord,
                        'oh_vector': oh_unit,
                        'oh_length': oh_length
                    })
    return {'oh_groups': oh_groups, 'ch_groups': ch_groups}


def calculate_ring_normals(df, functional_groups):
    """Calculates ring normal vectors to determine OH group orientations relative to ring plane."""
    normals = {}
    for oh_group in functional_groups['oh_groups']:
        res_num = oh_group['residue']
        mono_type = oh_group['monosaccharide']
        if (res_num, mono_type) not in normals:
            residue_df = df[df['residue_number'] == res_num].drop_duplicates('atom_name').set_index('atom_name')
            base_type = mono_type.split('(')[0]
            is_furanose = base_type.endswith('f')
            is_sialic = any(x in mono_type for x in ['Neu', 'Kdn']) or (not is_furanose and (base_type.startswith('Kdo') or any(x in base_type for x in {'Fru', 'Psi', 'Tag', 'Sor'})))
            if is_sialic:
                ring_atoms = ['C2', 'C3', 'C4', 'C5', 'C6', 'O6']
            elif is_furanose and any(x in base_type for x in {'Fru', 'Psi', 'Tag', 'Sor', 'Kdo'}):
                ring_atoms = ['C2', 'C3', 'C4', 'C5', 'O5']
            elif is_furanose:
                ring_atoms = ['C1', 'C2', 'C3', 'C4', 'O4']
            else:
                ring_atoms = ['C1', 'C2', 'C3', 'C4', 'C5', 'O5']
            ring_coords = residue_df.loc[[a for a in ring_atoms if a in residue_df.index], ['x', 'y', 'z']].to_numpy(dtype = float)
            normals[(res_num, mono_type)] = None
            if len(ring_coords) >= 3:
                centered = ring_coords - ring_coords.mean(axis = 0)
                normal = np.cross(centered, np.roll(centered, -1, axis = 0)).sum(axis = 0)
                normals[(res_num, mono_type)] = normal / np.linalg.norm(normal)
        normal = normals[(res_num, mono_type)]
        if normal is not None:
            oh_ring_angle = np.degrees(np.arccos(np.clip(np.dot(oh_group['oh_vector'], normal), -1, 1)))
            oh_group['oh_ring_angle'] = oh_ring_angle
            oh_group['equatorial'] = 60 < oh_ring_angle < 120
            oh_group['axial'] = oh_ring_angle < 30 or oh_ring_angle > 150
    return functional_groups


def get_functional_group_analysis(glycan, stereo = None, pdb_file = None, my_path = None):
    """Complete pipeline for analyzing functional group spatial arrangements."""
    stereo = _default_stereo(glycan, stereo)
    if pdb_file is None:
        pdb_file = get_example_pdb(glycan, stereo = stereo, my_path = my_path)
    df, interaction_dict = get_annotation(glycan, pdb_file, threshold = 3.5)
    if len(df) == 0:
        return {'error': 'No structure data available'}
    functional_groups = extract_functional_groups(df)
    functional_groups = calculate_ring_normals(df, functional_groups)
    # Calculate OH pair angles per residue
    residue_angles = {}
    for oh in functional_groups['oh_groups']:
        res_id = oh['residue']
        if res_id not in residue_angles:
            residue_angles[res_id] = []
    for i, oh1 in enumerate(functional_groups['oh_groups']):
        for j, oh2 in enumerate(functional_groups['oh_groups'][i + 1:], i + 1):
            if oh1['residue'] == oh2['residue']:  # Same residue
                cos_angle = np.dot(oh1['oh_vector'], oh2['oh_vector'])
                angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                residue_angles[oh1['residue']].append(angle)
    return {
        'functional_groups': functional_groups,
        'residue_angles': residue_angles,
        'glycan': glycan,
        'structure_file': pdb_file
    }


def analyze_torsion_torsion_correlations(glycan, stereo = None, my_path = None):
    """Analyzes correlations between all pairs of glycosidic torsion angles.
    Args:
      glycan (str): IUPAC glycan sequence
      stereo (str): Stereochemistry specification
      my_path (str): Custom path to PDB folders
    Returns:
      dict: Results containing torsion-torsion correlation matrix
    """
    stereo = _default_stereo(glycan, stereo)
    dfs, int_dicts = annotation_pipeline(glycan, threshold = 3.5, stereo = stereo, my_path = my_path)
    if len(dfs) < 2:
        return {'error': 'Insufficient conformations for correlation analysis'}
    torsion_data = []
    for df, int_dict in zip(dfs, int_dicts):
        if len(df) < 1:
            continue
        torsion_df = get_glycosidic_torsions(df, int_dict)
        if len(torsion_df) > 0:
            torsion_dict = {}
            for _, row in torsion_df.iterrows():
                linkage = row['linkage']
                torsion_dict[f"{linkage}_phi"] = row['phi']
                torsion_dict[f"{linkage}_psi"] = row['psi']
                if pd.notna(row['omega']):
                    torsion_dict[f"{linkage}_omega"] = row['omega']
            torsion_data.append(torsion_dict)
    if len(torsion_data) < 2:
        return {'error': 'Insufficient torsion data for analysis'}
    all_torsions = set()
    for td in torsion_data:
        all_torsions.update(td.keys())
    torsion_matrix = pd.DataFrame(index = range(len(torsion_data)), columns = sorted(all_torsions))
    for i, td in enumerate(torsion_data):
        for torsion in all_torsions:
            torsion_matrix.loc[i, torsion] = td.get(torsion, np.nan)
    torsion_matrix = torsion_matrix.dropna(axis = 1).astype(float)
    significant_correlations = []
    correlation_matrix = pd.DataFrame(index = torsion_matrix.columns, columns = torsion_matrix.columns)
    for col1, col2 in combinations(torsion_matrix.columns, 2):
        a1, a2 = np.radians(torsion_matrix[col1].values), np.radians(torsion_matrix[col2].values)
        hsic_val, p_val = hsic(np.column_stack([np.cos(a1), np.sin(a1)]), np.column_stack([np.cos(a2), np.sin(a2)]))
        correlation_matrix.loc[col1, col2] = hsic_val
        correlation_matrix.loc[col2, col1] = hsic_val
        if p_val < 0.05:
            significant_correlations.append({
                'torsion1': col1,
                'torsion2': col2,
                'hsic': hsic_val,
                'p_value': p_val
            })
    # Fill diagonal
    for col in torsion_matrix.columns:
        correlation_matrix.loc[col, col] = 1.0
    return {
        'glycan': glycan,
        'correlation_matrix': correlation_matrix.astype(float),
        'significant_correlations': significant_correlations,
        'n_conformations': len(torsion_data)
    }


@rescue_glycans
def get_hydrogen_bonds(glycan, stereo = None, my_path = None, fresh = False, distance = 3.5, angle = 120):
    """Identifies inter-residue hydrogen bonds and their population-weighted occupancy across conformer clusters.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
        distance (float): Maximum donor-acceptor distance in Angstrom.
        angle (float): Minimum donor-hydrogen-acceptor angle in degrees.
    Returns:
        pd.DataFrame: One row per hydrogen bond with donor/acceptor residue number, monosaccharide and atom, the population-weighted occupancy across conformers, and the weighted mean donor-acceptor distance and angle; requires explicit hydrogens, as in GlycoShape structures.
    """
    stereo = _default_stereo(glycan, stereo)
    keys = ['donor_residue', 'donor', 'donor_atom', 'acceptor_residue', 'acceptor', 'acceptor_atom']
    pdbs = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    weights = np.array(get_cluster_frequencies(glycan, my_path = my_path), dtype = float)
    weights = weights if len(weights) == len(pdbs) else np.ones(len(pdbs))
    bonds, total = [], 0
    for c, (pdb, w) in enumerate(zip(pdbs, weights)):
        df = get_annotation(glycan, pdb, threshold = 3.5)[0]
        if len(df) == 0:
            continue
        total += w
        df = df[df['monosaccharide'] != 'ROH']
        polar, hydrogens = df[df['element'].isin(['O', 'N'])], df[df['element'] == 'H']
        p_xyz, h_xyz = polar[['x', 'y', 'z']].to_numpy(dtype = float), hydrogens[['x', 'y', 'z']].to_numpy(
            dtype = float)
        if len(p_xyz) == 0 or len(h_xyz) == 0:
            continue
        h_p = np.linalg.norm(h_xyz[:, None] - p_xyz[None], axis = 2)
        donor = h_p.argmin(axis = 1)
        bonded = h_p[np.arange(len(h_xyz)), donor] < 1.2
        h_xyz, donor = h_xyz[bonded], donor[bonded]
        h_d, h_a = p_xyz[donor] - h_xyz, p_xyz[None] - h_xyz[:, None]
        d_a = np.linalg.norm(p_xyz[donor][:, None] - p_xyz[None], axis = 2)
        dha = np.degrees(np.arccos(np.clip(np.einsum('ij,ikj->ik', h_d, h_a) / (
                    np.linalg.norm(h_d, axis = 1)[:, None] * np.linalg.norm(h_a, axis = 2)), -1, 1)))
        res, mono, atom = polar['residue_number'].to_numpy(), polar['IUPAC'].to_numpy(), polar[
            'atom_name'].to_numpy()
        for h, a in np.argwhere((d_a <= distance) & (dha >= angle) & (res[donor][:, None] != res[None])):
            bonds.append({'conformer': c, 'donor_residue': res[donor[h]], 'donor': mono[donor[h]],
                          'donor_atom': atom[donor[h]], 'acceptor_residue': res[a],
                          'acceptor': mono[a], 'acceptor_atom': atom[a], 'weight': w, 'distance': d_a[h, a],
                          'angle': dha[h, a]})
    if not bonds:
        return pd.DataFrame(columns = keys + ['occupancy', 'distance', 'angle'])
    bonds = pd.DataFrame(bonds).drop_duplicates(['conformer'] + keys)
    bonds['w_distance'], bonds['w_angle'] = bonds['distance'] * bonds['weight'], bonds['angle'] * bonds['weight']
    out = bonds.groupby(keys, as_index = False)[['weight', 'w_distance', 'w_angle']].sum()
    out['occupancy'] = (out['weight'] / total).round(3)
    out['distance'], out['angle'] = (out['w_distance'] / out['weight']).round(2), (
                out['w_angle'] / out['weight']).round(2)
    return out[keys + ['occupancy', 'distance', 'angle']].sort_values('occupancy', ascending = False).reset_index(
        drop = True)


def calculate_hydrodynamic_radii(coords, radii, beads = 800):
    """Calculates the hydrodynamic radii of one rigid structure with a shell model, the method of HYDROPRO.
    The surface of the atoms is tiled with small beads, whose Rotne-Prager-Yamakawa interaction (with its form for overlapping beads) is solved for the friction on the six rigid motions and on five straining flows, and three tilings are extrapolated linearly to zero bead size. Translation is read at the center of diffusion, rotation from the trace of the rotational diffusion tensor, and viscosity with the particle free to drift but held from turning, the zero-shear limit a capillary viscometer measures. Spheres and ellipsoids of axial ratio 0.5 to 4 come out within 0.6% in translation, 2% in rotation, and 2.5% in viscosity.
    Args:
        coords (np.ndarray): Atom coordinates in Angstrom, shape [N, 3]; heavy atoms only when the radii are united-atom radii.
        radii (np.ndarray): Radius of each atom in Angstrom, bound water included.
        beads (int): About this many beads tile the surface at the finest of the three tilings, never closer than 1 Angstrom; the time goes as its cube.
    Returns:
        tuple: (Rh, Rr, Rv) in Angstrom, the radii of the spheres with the structure's translational diffusion coefficient, rotational correlation time, and intrinsic viscosity.
    """
    x, radius = np.asarray(coords, dtype = float), np.asarray(radii, dtype = float)
    strain = [np.array(m, dtype = float) / np.sqrt(np.sum(np.square(m))) for m in ([[1, 0, 0], [0, -1, 0], [0, 0, 0]], [[1, 0, 0], [0, 1, 0], [0, 0, -2]], [[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]])]
    grid, size, found = [1.2], [], []
    for k in range(4):  # the first pass only measures the surface, which sets how coarse 'beads' lets the three tilings be
        fine, pts, area = min(grid[k], 1.7), [], []
        for i in range(len(x)):
            n = max(8, int(round(4 * np.pi * radius[i] ** 2 / fine ** 2)))
            dot = np.arange(n) + 0.5
            d = x[i] + radius[i] * np.stack([np.cos(np.pi * (1 + 5 ** 0.5) * dot) * np.sin(np.arccos(1 - 2 * dot / n)), np.sin(np.pi * (1 + 5 ** 0.5) * dot) * np.sin(np.arccos(1 - 2 * dot / n)), 1 - 2 * dot / n], 1)
            gap = np.linalg.norm(d[:, None, :] - x[None, :, :], axis = 2)
            gap[:, i] = np.inf
            pts.append(d[(gap >= radius[None, :] - 1e-9).all(1)])
            area.append(np.full(len(pts[-1]), 4 * np.pi * radius[i] ** 2 / n))
        pts, area = np.vstack(pts), np.concatenate(area)
        if k == 0:
            grid += [max(1.0, np.sqrt(area.sum() / beads)) * f for f in (1.5, 1.25, 1.0)]
            continue
        if grid[k] > 1.7:  # dots are never laid more than 1.7 Angstrom apart; a coarser tiling merges those that fall into one cubic cell into their area-weighted centroid
            _, cell = np.unique(np.floor(pts / grid[k]).astype(int), axis = 0, return_inverse = True)
            total = np.bincount(cell.ravel(), weights = area)
            pts, area = np.stack([np.bincount(cell.ravel(), weights = area * pts[:, c]) / total for c in range(3)], 1), total
        n, sigma, pts = len(pts), np.sqrt(area / np.pi), pts - pts.mean(0)
        rij = pts[:, None, :] - pts[None, :, :]
        r = np.linalg.norm(rij, axis = 2)
        np.fill_diagonal(r, 1.0)
        rhat, si, sj = rij / r[..., None], sigma[:, None], sigma[None, :]
        far, inside = r >= si + sj, r <= np.abs(si - sj)
        along = np.where(inside, 1 / (6 * np.pi * np.maximum(si, sj)), np.where(far, (1 + (si ** 2 + sj ** 2) / (3 * r ** 2)) / (8 * np.pi * r), (16 * r ** 3 * (si + sj) - ((si - sj) ** 2 + 3 * r ** 2) ** 2) / (32 * r ** 3) / (6 * np.pi * si * sj)))
        across = np.where(inside, 0.0, np.where(far, (1 - (si ** 2 + sj ** 2) / r ** 2) / (8 * np.pi * r), 3 * ((si - sj) ** 2 - r ** 2) ** 2 / (32 * r ** 3) / (6 * np.pi * si * sj)))
        M = along[:, :, None, None] * np.eye(3) + across[:, :, None, None] * rhat[:, :, :, None] * rhat[:, :, None, :]
        M[np.arange(n), np.arange(n)] = np.eye(3)[None] / (6 * np.pi * sigma)[:, None, None]
        arm = np.zeros((n, 3, 3))
        arm[:, 0, 1], arm[:, 0, 2], arm[:, 1, 0], arm[:, 1, 2], arm[:, 2, 0], arm[:, 2, 1] = -pts[:, 2], pts[:, 1], pts[:, 2], -pts[:, 0], -pts[:, 1], pts[:, 0]
        C = np.concatenate([np.broadcast_to(np.eye(3), (n, 3, 3)), -arm], 2).reshape(3 * n, 6)
        U = np.stack([(pts @ E).reshape(-1) for E in strain], 1)
        F = np.linalg.solve(M.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n), np.hstack([C, U]))  # the friction matrix applied to the six rigid motions and the five straining flows, without inverting the mobility
        D = np.linalg.inv(C.T @ F[:, :6])
        Dtt, Dtr, Drr = D[:3, :3], D[3:, :3], D[3:, 3:]
        p = np.linalg.solve(np.trace(Drr) * np.eye(3) - Drr, np.array([Dtr[1, 2] - Dtr[2, 1], Dtr[2, 0] - Dtr[0, 2], Dtr[0, 1] - Dtr[1, 0]]))
        shift = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])  # to the center of diffusion, where the translational tensor is smallest
        drift = C[:, :3].T @ F[:, 6:]
        stress = np.trace(U.T @ F[:, 6:]) - np.trace(drift.T @ np.linalg.inv(C[:, :3].T @ F[:, :3]) @ drift)  # the particle follows each flow force-free but does not turn: Brownian rotation overwhelms the flow, and its mean angular velocity is the fluid's, zero in pure strain
        size.append(sigma.mean())
        found.append((1 / (2 * np.pi * min(np.trace(Dtt - shift @ Drr @ shift + Dtr.T @ shift - shift @ Dtr), np.trace(Dtt))), (8 * np.pi * np.trace(Drr) / 3) ** (-1 / 3), (3 * stress / (100 * np.pi)) ** (1 / 3)))
    return tuple(float(v) for v in np.polyfit(size, np.array(found), 1)[1])


@rescue_glycans
def get_hydrodynamic_radii(glycan, stereo = None, my_path = None, fresh = False, temperature = 298.15, d2o = 0.0, hydration = 0.6, beads = 800):
    """Predicts how fast a glycan diffuses and tumbles in water and how much it thickens it, from its conformer clusters weighted by population.
    Each conformer's radii come from calculate_hydrodynamic_radii on its united heavy atoms: translation and rotation on the bare surface, and viscosity with a layer of bound water, fitted once on the intrinsic viscosity of glucose at 25 C. Conformers interconvert faster than the molecule diffuses, so the reciprocal of the translational radius is averaged, as the diffusion coefficient goes, and the cubes of the other two, as a correlation time and an intrinsic viscosity go.
    Args:
        glycan (str): IUPAC glycan sequence.
        stereo (str, optional): 'alpha' or 'beta' stereochemistry.
        my_path (str, optional): Custom path to PDB folders.
        fresh (bool): If True, fetches fresh cluster frequencies.
        temperature (float): Temperature in Kelvin, which sets the viscosity of water.
        d2o (float): Share of heavy water in the solvent, 0 to 1; pure D2O is 1.23 times as viscous as H2O.
        hydration (float): Thickness of bound water on every atom for the viscometric radius, in Angstrom.
        beads (int): About this many beads tile each conformer's surface.
    Returns:
        dict: 'Rh', 'Rr', and 'Rv', the radii in Angstrom of the spheres with the glycan's translational diffusion, rotational correlation time, and intrinsic viscosity, and those three at infinite dilution: 'D' (1e-10 m2/s), 'tau_c' (ns), and 'intrinsic_viscosity' (mL/g), which needs explicit hydrogens for the molar mass, as in GlycoShape structures.
    """
    stereo = _default_stereo(glycan, stereo)
    pdbs = fetch_pdbs(glycan, stereo = stereo, my_path = my_path)
    weights = np.array(get_cluster_frequencies(glycan, my_path = my_path), dtype = float)
    weights = weights if len(weights) == len(pdbs) else np.ones(len(pdbs))
    if not pdbs:
        return {}
    radii = []
    for pdb in pdbs:
        df = extract_3D_coordinates(pdb)
        heavy = df[df['element'] != 'H']
        xyz, r = heavy[['x', 'y', 'z']].to_numpy(dtype = float), heavy['element'].map(_UNITED_RADII).to_numpy(dtype = float)
        radii.append((*calculate_hydrodynamic_radii(xyz, r, beads = beads)[:2], calculate_hydrodynamic_radii(xyz, r + hydration, beads = beads)[2]))
    radii, w = np.array(radii), weights / weights.sum()
    Rh, Rr, Rv = 1 / (w / radii[:, 0]).sum(), (w * radii[:, 1] ** 3).sum() ** (1 / 3), (w * radii[:, 2] ** 3).sum() ** (1 / 3)
    eta, kT = 1e-3 * 0.02939 * np.exp(507.88 / (temperature - 149.3)) * (1 + 0.23 * d2o), 1.380649e-23 * temperature  # water's viscosity in Pa s by Vogel's equation
    return {'Rh': round(float(Rh), 3), 'Rr': round(float(Rr), 3), 'Rv': round(float(Rv), 3), 'D': round(float(kT / (6 * np.pi * eta * Rh * 1e-10) * 1e10), 3),
            'tau_c': round(float(4 * np.pi * eta * (Rr * 1e-10) ** 3 / (3 * kT) * 1e9), 4),
            'intrinsic_viscosity': round(float(10 * np.pi * 6.02214076e23 * (Rv * 1e-8) ** 3 / (3 * df['element'].map(_ATOMIC_MASS).sum())), 3)}
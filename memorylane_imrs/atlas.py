"""ROI definitions: order, names and networks of the 107 regions of the individual atlases.

All ROI-level results are stored in ATLAS ORDER, i.e. by atlas label: 1-100 = Schaefer-100 parcels in the order of
the 7-network version (Schaefer et al., 2018), 101-107 = bilateral subcortical structures (FreeSurfer aseg).

Used by: `memorylane_imrs.plotting` and the analysis notebooks.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from nilearn import datasets

N_CORTICAL = 100
SUBCORTICAL_NAMES = ["Hippocampus", "Amygdala", "Thalamus", "Caudate", "Putamen", "Pallidum", "Accumbens"]
N_ROIS = N_CORTICAL + len(SUBCORTICAL_NAMES)
ROIS = np.arange(1, N_ROIS + 1)

# Yeo 7 networks, with their canonical colours
NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NETWORK_RGB = [(120, 18, 134), (70, 130, 180), (0, 118, 14), (196, 58, 250),
               (220, 248, 164), (230, 148, 34), (205, 62, 78)]
NETWORK_COLORS = [tuple(c / 255 for c in rgb) for rgb in NETWORK_RGB]

# Schaefer-100 7-network annotations on fsaverage5, for surface plots
_ANNOT_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
              "Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage5/label/"
              "{hemi}.Schaefer2018_100Parcels_7Networks_order.annot")
_ANNOT_MD5 = {"lh": "8b20a1e1b9097b4611fc45f577a28291", "rh": "f949b43ad7df9ddf8f4d5e30f5a35fad"}


# --- ROI names and networks ---

def _cortical_labels():
    """Schaefer-100 7-network label strings (e.g. '7Networks_LH_Vis_1'), in atlas order."""
    labels = datasets.fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, verbose=0)["labels"]
    labels = [label.decode() if isinstance(label, bytes) else label for label in labels]
    return [label for label in labels if label != "Background"]


def roi_names():
    """Name of every ROI, {atlas label: name} (e.g. 1: '7Networks_LH_Vis_1', 101: 'Hippocampus')."""
    return dict(zip(ROIS, _cortical_labels() + SUBCORTICAL_NAMES))


def cortical_networks():
    """Yeo network of each cortical ROI, in atlas order, shape (100,)."""
    return np.array([label.split("_")[2] for label in _cortical_labels()])


# --- Surface annotation ---

def fetch_surface_annot():
    """Download (once) the Schaefer-100 7-network fsaverage5 annotations; return {'lh': path, 'rh': path}."""
    folder = Path(datasets.get_data_dirs()[0]) / "schaefer_2018_fsaverage5"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for hemi, md5 in _ANNOT_MD5.items():
        path = folder / f"{hemi}.Schaefer2018_100Parcels_7Networks_order.annot"
        if not path.exists():
            urllib.request.urlretrieve(_ANNOT_URL.format(hemi=hemi), path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f"{path} differs from the published annotation; delete it and retry.")
        paths[hemi] = path
    return paths

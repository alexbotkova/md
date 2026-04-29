import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

def load_xvg(file):
    return np.loadtxt(os.path.expanduser(file), comments=['@', '#'])


def ps_to_ns(time_ps):
    return time_ps / 1000


def mean(arr):
    return float(round(np.mean(arr), 3))


def _plot(x, y, title, xlabel, ylabel, ylim=None, xlim=None, labels = None):
    plt.figure(figsize=(7,5))
    if labels:
        for i in range(y.shape[1]):
            plt.plot(x, y[:, i], label=labels[i])
        plt.legend(fontsize=8, ncol=2)
    else:
        plt.plot(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim:
        plt.ylim(*ylim)
    if xlim:
        plt.xlim(*xlim)
    plt.tight_layout()
    plt.show()


def _helper(xvg, convert_time, name=None, multicolumn=False):
    loaded = load_xvg(xvg)
    x_axis = ps_to_ns(loaded[:,0]) if convert_time else loaded[:,0]
    y_axis = loaded[:,1] if not multicolumn else loaded[:,1:]
    if name:
        print(f"Mean {name}:", mean(y_axis), "nm")
    return x_axis, y_axis


def plot_rmsd(rmsd_xvg, pocket=False):
    time, rmsd = _helper(rmsd_xvg, True, "RMSD")
    title = "C-alpha RMSD"
    title += " for selected pocket residues" if pocket else ""
    _plot(time, rmsd, title, "Time (ns)", "RMSD (nm)", (0, 0.7))


def plot_rmsf(rmsf_xvg, pocket=False):
    residue, rmsf = _helper(rmsf_xvg, False, "RMSF")
    title = "Residue Flexibility (RMSF)"
    title += " for selected pocket residues" if pocket else ""
    _plot(residue, rmsf, "Residue Flexibility (RMSF)", "Residue", "RMSF (nm)", (0, 0.7))


def plot_rmsf_barplot(rmsf_xvg, pocket=False):
    loaded = load_xvg(rmsf_xvg)
    resids = loaded[:, 0].astype(int)
    rmsf = loaded[:, 1]

    title = "Residue Flexibility (RMSF)"
    title += " for selected pocket residues" if pocket else ""

    plt.figure(figsize=(7,5))
    plt.bar(resids, rmsf)
    plt.xlabel("Residue")
    plt.ylabel("RMSF (nm)")
    plt.title(title)

    step = max(1, len(resids)//3)
    plt.xticks(resids[::step])

    plt.xlim((0, 120))
    plt.ylim((0, 0.7))
    plt.show()


def plot_gyr(gyr_xvg):
    time, rg = _helper(gyr_xvg, True, "Rg")
    _plot(time, rg, "Radius of Gyration", "Time (ns)", "Rg (nm)", ylim=(1.2, 1.5))


def plot_dssp(dssp_xvg):

    def _extract_labels(dssp_xvg):
        labels = []
        with open(dssp_xvg) as f:
            for line in f:
                if line.startswith("@ s") and "legend" in line:
                    labels.append(line.split('"')[1])
        return labels
    
    labels = _extract_labels(dssp_xvg)
    time, dssp = _helper(dssp_xvg, True, multicolumn=True)
    _plot(time, dssp, "Number of Secondary Structures", "Time (ns)", "Secondary Structures", labels=labels)


def plot_helicity(helicity_xvg):
    residue, time_percentage = _helper(helicity_xvg, False, None, False)
    _plot(residue, time_percentage, "Helicity per Residue", "Residue", "Percentage of Time", xlim=(0, 120))

def plot_dssp_dat(dssp_dat):
    plt.figure(figsize=(7,5))
    mapping = {
        'H': 1, 'E': 2, 'T': 3, 
        'S': 4, 'G': 1, 'B': 2,
    }

    data = []
    with open(dssp_dat) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append([mapping.get(c, 0) for c in line])

    data = np.array(data)

    cmap = ListedColormap([
        '#FFFFFF',  # 0 Coil
        '#0000FF',  # 1 Helix (H, G, I)
        '#808080',  # 2 Bridge (E, B)
        '#FFFF00',  # 3 Turn
        '#00A000'   # 4 Bend
    ])

    plt.imshow(data.T, aspect='auto', cmap=cmap, vmin=0, vmax=4)

    plt.xlabel("Time")
    plt.ylabel("Residue")
    plt.title("Secondary structure")

    labels = [
        ("Coil", '#FFFFFF'),
        ("Helix", '#0000FF'),
        ("Sheet", '#808080'),
        ("Turn", '#FFFF00'),
        ("Bend", '#00A000')
    ]

    patches = [mpatches.Patch(color=c, label=l) for l, c in labels]
    plt.legend(handles=patches, bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()
    plt.show()

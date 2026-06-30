#!/usr/bin/env python3
"""
combine_phases_plot_v2.py — 2x2 publication-style band+DOS comparison figure
across the 4 phases (pbe, pbe_soc, pbe_mbj, pbe_mbj_soc) at one pressure,
using the NEW dense oC k-path band data (in <P>_band_<phase>/ subfolders) and
the OLD DOS data (in original SCF save dirs).

Usage:
    python3 combine_phases_plot_v2.py PRESSURE_DIR PRESSURE_TAG

Example:
    python3 combine_phases_plot_v2.py /home/shahi/WIEN2k/ZrTe5_2Gpa 2Gpa

Reads (per phase):
    band:    <PRESSURE_DIR>/<TAG>_band_<phase>/<TAG>_band_<phase>.spaghetti_ene
    dos:     <PRESSURE_DIR>/<TAG>_band_<phase>/<TAG>_band_<phase>.dos1ev   (already copied)
    klist:   <PRESSURE_DIR>/<TAG>_band_<phase>/<TAG>_band_<phase>.klist_band

Writes:
    <PRESSURE_DIR>/<TAG>_combined_4phase_band_dos_v2.pdf  (and .png)
"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import AutoMinorLocator

matplotlib.rcParams.update({
    "font.family":"DejaVu Serif", "font.size":10,
    "axes.labelsize":11, "axes.titlesize":11,
    "xtick.labelsize":9, "ytick.labelsize":9,
    "xtick.direction":"in","ytick.direction":"in",
    "xtick.major.size":4,"ytick.major.size":4,
    "xtick.minor.size":2,"ytick.minor.size":2,
    "axes.linewidth":0.9, "lines.linewidth":0.7,
    "legend.fontsize":8, "savefig.dpi":300, "savefig.bbox":"tight",
})

PHASES = [("pbe","PBE"), ("pbe_soc","PBE+SOC"),
          ("pbe_mbj","PBE+MBJ"), ("pbe_mbj_soc","PBE+MBJ+SOC")]

PLOT_EMIN = float(os.environ.get("PLOT_EMIN", -2.0))
PLOT_EMAX = float(os.environ.get("PLOT_EMAX",  2.0))

def parse_klist(fname):
    labels=[]; idx=0
    with open(fname) as f:
        for ln in f:
            ln=ln.rstrip()
            if not ln or ln.strip()=="END": continue
            if ln[0]!=" ":
                lab=ln.split()[0]
                lab=lab.replace("GAMMA",r"$\Gamma$").replace("X_1",r"$X_1$").replace("A_1",r"$A_1$")
                labels.append((idx,lab))
            idx+=1
    return labels

def parse_spaghetti(fname):
    bands=[]; cur=[]; k_dist=None
    with open(fname) as f:
        for ln in f:
            s=ln.strip()
            if s.startswith("bandindex"):
                if cur:
                    arr=np.array(cur); bands.append(arr[:,4])
                    if k_dist is None: k_dist=arr[:,3]
                cur=[]
                continue
            if not s: continue
            v=s.split()
            if len(v)>=5: cur.append([float(x) for x in v[:5]])
    if cur:
        arr=np.array(cur); bands.append(arr[:,4])
        if k_dist is None: k_dist=arr[:,3]
    return k_dist, bands

def parse_dos1ev(fname):
    """tetra dos1ev format: header + (E_eV, total_DOS_per_atom_per_eV) per line.
       Some columns may include partial DOS — we just read first 2 numerical cols."""
    e=[]; tot=[]
    with open(fname) as f:
        for ln in f:
            s=ln.strip()
            if s.startswith("#") or not s: continue
            v=s.split()
            try:
                e.append(float(v[0])); tot.append(float(v[1]))
            except (ValueError, IndexError): continue
    return np.array(e), np.array(tot)

def get_ef(scf_path):
    if not os.path.isfile(scf_path): return None
    with open(scf_path) as f:
        for ln in f:
            if ":FER" in ln:
                m=re.search(r"=\s*(-?[\d.]+)",ln)
                if m: return float(m.group(1))
    return None

def load_phase(pdir, tag, phase):
    """Try v2 subfolder. Return dict with 'available', 'k_dist', 'bands',
    'dos_e', 'dos_d', 'ef_ry', 'klabels', or 'available':False."""
    sub = os.path.join(pdir, f"{tag}_band_{phase}")
    case = f"{tag}_band_{phase}"
    spag = os.path.join(sub, f"{case}.spaghetti_ene")
    dos  = os.path.join(sub, f"{case}.dos1ev")
    scf  = os.path.join(sub, f"{case}.scf")
    klist= os.path.join(sub, f"{case}.klist_band")
    if not os.path.isfile(spag) or os.path.getsize(spag)==0:
        return {"available":False,"reason":f"no spaghetti at {spag}"}
    k_dist, bands = parse_spaghetti(spag)
    if not bands: return {"available":False,"reason":"empty bands"}
    dos_e, dos_d = (np.array([]), np.array([]))
    if os.path.isfile(dos) and os.path.getsize(dos)>0:
        dos_e, dos_d = parse_dos1ev(dos)
    klabs = parse_klist(klist) if os.path.isfile(klist) else []
    ef = get_ef(scf)
    return {"available":True,"k_dist":k_dist,"bands":bands,
            "dos_e":dos_e,"dos_d":dos_d,"klabels":klabs,"ef_ry":ef}

def main():
    if len(sys.argv)<3:
        print(__doc__); sys.exit(1)
    pdir, tag = sys.argv[1], sys.argv[2]
    print(f"Pressure: {tag}  dir: {pdir}")
    panels=[]
    for ph,title in PHASES:
        d = load_phase(pdir, tag, ph)
        d["title"]=title; d["phase"]=ph
        if d.get("available"):
            print(f"  ✓ {ph:14s}  {len(d['bands'])} bands × {len(d['k_dist'])} k-pts  EF={d['ef_ry']}")
        else:
            print(f"  ✗ {ph:14s}  ({d.get('reason','?')})")
        panels.append(d)

    fig = plt.figure(figsize=(12,10))
    outer = GridSpec(2,2, figure=fig, wspace=0.18, hspace=0.30,
                     left=0.06, right=0.98, top=0.93, bottom=0.06)

    for i,d in enumerate(panels):
        row,col = i//2, i%2
        inner = GridSpecFromSubplotSpec(1,2, subplot_spec=outer[row,col],
                                         width_ratios=[2.5,1], wspace=0.05)
        ax_b = fig.add_subplot(inner[0,0])
        ax_d = fig.add_subplot(inner[0,1], sharey=ax_b)

        if d.get("available"):
            for b in d["bands"]:
                ax_b.plot(d["k_dist"], b, color="#1a4d8b", lw=0.6)
            # ticks at high-sym
            ticks = [d["k_dist"][i] for i,_ in d["klabels"] if i<len(d["k_dist"])]
            labs  = [lab for _,lab in d["klabels"]]
            ax_b.set_xticks(ticks); ax_b.set_xticklabels(labs, fontweight="bold", fontsize=8)
            for t in ticks: ax_b.axvline(t,color="#bbb",lw=0.4)
            ax_b.axhline(0,color="#888",lw=0.6,ls=":")
            ax_b.set_xlim(d["k_dist"].min(), d["k_dist"].max())

            if d["dos_e"].size:
                mask = (d["dos_e"]>=PLOT_EMIN-0.5) & (d["dos_e"]<=PLOT_EMAX+0.5)
                ax_d.fill_betweenx(d["dos_e"][mask], 0, d["dos_d"][mask],
                                   color="#88aacc", alpha=0.6)
                ax_d.plot(d["dos_d"][mask], d["dos_e"][mask], color="#1a4d8b", lw=0.7)
                ax_d.set_xlim(0, max(d["dos_d"][mask].max()*1.1, 0.1))
            ax_d.axhline(0,color="#888",lw=0.6,ls=":")
        else:
            ax_b.text(0.5,0.5,f"{d['phase']}\nMISSING\n{d.get('reason','')}",
                      ha="center", va="center", transform=ax_b.transAxes,
                      fontsize=8, color="red")
            ax_d.text(0.5,0.5,"–",ha="center",va="center",transform=ax_d.transAxes)

        ax_b.set_ylim(PLOT_EMIN, PLOT_EMAX)
        ax_b.set_ylabel(r"$E - E_F$ (eV)" if col==0 else "")
        ax_b.tick_params(top=True, right=True, which="both")
        ax_b.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax_b.set_title(d["title"], fontsize=11, fontweight="bold", pad=4)
        ax_d.tick_params(labelleft=False, top=True, right=True, which="both")
        ax_d.set_xlabel("DOS",fontsize=9)
        ax_d.tick_params(axis="x", labelsize=7)

    fig.suptitle(f"ZrTe$_5$ at {tag} — band structure (new oC k-path) + total DOS",
                 fontsize=13, fontweight="bold", y=0.985)

    out_pdf = os.path.join(pdir, f"{tag}_combined_4phase_band_dos_v2.pdf")
    out_png = os.path.join(pdir, f"{tag}_combined_4phase_band_dos_v2.png")
    fig.savefig(out_pdf); fig.savefig(out_png, dpi=300)
    print(f"\nSaved → {out_pdf}")
    print(f"Saved → {out_png}")

if __name__=="__main__":
    main()

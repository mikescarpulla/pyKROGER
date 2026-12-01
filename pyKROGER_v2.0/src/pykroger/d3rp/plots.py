"""Plots of a KROGER.D3RP1D anneal.

MATLAB: D3RP/D3RP_plot_results.m.
"""

import numpy as np

from ..kinetics.species import kinetic_species


def _depth(depth_um, use_log):
    return np.maximum(depth_um, 1e-4) if use_log else depth_um


def _depth_axis(axis, use_log):
    if use_log:
        axis.set_xscale('log')
        axis.set_xlabel('Depth below the front surface (µm)  [surface plotted at 1e-4 µm]')
    else:
        axis.set_xlabel('Depth below the front surface (µm)')


def plot_results(result, defects, conditions, times=None, min_conc=1e12, depth_scale='log'):
    """Figures of a KROGER.D3RP1D result (with the defects and conditions of the run).

    1: band diagram (EC, EV, EFn, EFp) vs depth at selected times
    2: defect-family totals at the final time (initial profiles dashed)
    3: all electronic carriers vs depth at selected times
    4: depth-integrated family totals and surface growth vs time
    5: local chemical potential of each element with native defects
    times: output times (s) to plot (default: six spread over the run);
    min_conc: threshold (cm^-3) for showing a family; depth_scale 'log' or 'linear'.
    Returns the list of figures.
    """
    import matplotlib.pyplot as plt

    t = np.asarray(result.t)
    nt = t.size
    if times is None:
        pick = np.unique(np.round(np.linspace(0, nt - 1, 6)).astype(int))
    else:
        pick = np.array([int(np.argmin(np.abs(t - time))) for time in np.atleast_1d(times)])
    use_log = depth_scale == 'log'
    species = kinetic_species(defects, conditions, conditions.T_anneal)
    fam = species.fam_names
    colors = plt.cm.tab10(np.arange(max(pick.size, 1)) % 10)
    figures = []

    # 1 band diagram
    figure, axis = plt.subplots(num=1, clear=True)
    for k, index in enumerate(pick):
        P = result.prof[index]
        d = _depth(P.depth_um, use_log)
        axis.plot(d, P.EC, '-', color=colors[k], label=f't = {t[index]:.3g} s')
        axis.plot(d, P.EV, '-', color=colors[k])
        axis.plot(d, P.EFn, '--', color=colors[k])
        axis.plot(d, P.EFp, ':', color=colors[k])
    _depth_axis(axis, use_log)
    axis.set_ylabel('Energy (eV, KROGER scale)')
    axis.set_title('Band diagram: E_C, E_V (solid), E_Fn (dashed), E_Fp (dotted)')
    axis.legend(loc='best')
    axis.grid(True)
    figures.append(figure)

    # 2 defect family totals, final vs initial
    figure, axis = plt.subplots(num=2, clear=True)
    P0 = result.prof[0]
    P1 = result.prof[-1]
    show = np.flatnonzero((P1.Cfam.max(axis=0) > min_conc) | (P0.Cfam.max(axis=0) > min_conc))
    family_colors = plt.cm.tab20(np.arange(max(show.size, 1)) % 20)
    for k, f in enumerate(show):
        axis.plot(_depth(P1.depth_um, use_log), P1.Cfam[:, f], '-', color=family_colors[k], linewidth=1.5, label=fam[f])
        axis.plot(_depth(P0.depth_um, use_log), P0.Cfam[:, f], '--', color=family_colors[k])
    axis.set_yscale('log')
    _depth_axis(axis, use_log)
    axis.set_ylabel('Concentration (cm$^{-3}$)')
    axis.set_title(f'Defect totals at t = {t[-1]:.3g} s (solid) and t = 0 (dashed)')
    axis.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    axis.grid(True)
    figures.append(figure)

    # 3 electronic carriers
    figure, axis = plt.subplots(num=3, clear=True)
    styles = ['-', ':', '-.', '--']
    for k, index in enumerate(pick):
        P = result.prof[index]
        d = _depth(P.depth_um, use_log)
        for kc in range(species.ncar):
            label = species.names[species.icar[kc]] if k == 0 else None
            axis.plot(d, P.C[:, species.icar[kc]], styles[kc % len(styles)], color=colors[k], label=label)
    axis.set_yscale('log')
    _depth_axis(axis, use_log)
    axis.set_ylabel('Concentration (cm$^{-3}$)')
    axis.set_title('Electronic carriers (line style = carrier, color = time as in fig. 1)')
    axis.legend(loc='best')
    axis.grid(True)
    figures.append(figure)

    # 4 integrated totals and growth vs time
    figure, (top, bottom) = plt.subplots(2, 1, num=4, clear=True)
    tt = t[1:]
    A = result.areal_fam[:, 1:]
    for f in np.flatnonzero(A.max(axis=1) > min_conc * 1e-4):
        top.plot(tt, A[f], label=fam[f])
    top.set_xscale('log')
    top.set_yscale('log')
    top.set_xlabel('Time (s)')
    top.set_ylabel('Areal density (cm$^{-2}$)')
    top.set_title('Depth-integrated defect totals (simulated domain)')
    top.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    top.grid(True)
    bottom.plot(tt, result.growth_L_nm[1:], '-', label='front surface')
    if not result.symmetric:
        bottom.plot(tt, result.growth_R_nm[1:], '--', label='back surface')
    bottom.set_xscale('log')
    bottom.set_xlabel('Time (s)')
    bottom.set_ylabel('Surface advance (nm)')
    bottom.set_title('Surface advance from out-diffused atoms of the growth element')
    bottom.legend(loc='best')
    bottom.grid(True)
    figures.append(figure)

    # 5 local element chemical potentials
    P_first = result.prof[pick[0]]
    elements = np.flatnonzero(np.any(np.isfinite(P_first.mu), axis=0))
    figure, axes = plt.subplots(max(elements.size, 1), 1, num=5, clear=True, squeeze=False)
    for m, element in enumerate(elements):
        axis = axes[m, 0]
        name = defects.element_names[element]
        for k, index in enumerate(pick):
            P = result.prof[index]
            axis.plot(_depth(P.depth_um, use_log), P.mu[:, element], color=colors[k], label=f't = {t[index]:.3g} s')
        _depth_axis(axis, use_log)
        axis.set_ylabel(f'μ_{name} (eV)')
        axis.set_title(f'Local {name} chemical potential (from its native defects)')
        if m == 0:
            axis.legend(loc='best')
        axis.grid(True)
    figures.append(figure)
    return figures

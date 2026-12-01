"""Saving and plotting equilibrium and full-quench results.

MATLAB: core/KROGER_Save_Full_Equilibrium_Outputs.m,
KROGER_Save_Full_Quench_Outputs.m, KROGER_Plot_Outputs.m,
KROGER_Validate_and_Save_Conditions_and_Do_Calculations.m.

The text files are tab-separated with one header row, as written by the
MATLAB scripts; the complete solution is also saved as pyKROGER JSON
(instead of the MATLAB workspace .mat file).
"""

import os

import numpy as np

from .io import save_json
from .loops import group_defects, load_grouping
from .struct import Struct


def save_names(conditions, root, folder=None):
    """Sets the output file names (conditions.save_pname, *_save_fname) from a base name."""
    conditions.save_pname = folder if folder is not None else os.getcwd()
    conditions.conditions_save_fname = root + '_calculation_conditions'
    conditions.equilib_save_fname = root + '_equilib_dark_sol'
    conditions.fullquench_save_fname = root + '_fullquench_dark_sol'
    conditions.elements_save_fname = root + '_element_totals'
    conditions.grouping_save_fname = root + '_grouped_defects'
    return conditions


def _write_table(path, headers, table):
    table = np.atleast_2d(table)
    with open(path, 'w', newline='') as handle:
        handle.write('\t'.join(str(h) for h in headers) + '\r\n')
        for row in table:
            handle.write('\t'.join(repr(float(v)) for v in row) + '\r\n')


def _column(value, rows):
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        return np.full((rows, 1), float(value))
    return value.reshape(rows, -1)


def _solution_table(sol, conditions, defects, quantity, with_elements, columns, is_quench):
    rows = np.atleast_1d(sol.T_equilibrium).size
    blocks = [_column(sol.T_equilibrium, rows), _column(sol.charge_bal_err, rows),
              _column(sol.get('element_bal_err', np.zeros(rows)), rows), _column(sol.get('tot_bal_err', np.zeros(rows)), rows),
              np.atleast_2d(sol.get('mu', np.zeros((rows, int(defects.num_elements)))))]
    headers = ['T_equilibrium (K)', 'charge_bal_err', 'element_bal_err', 'tot_bal_err'] + list(defects.get('mu_names_with_units', defects.element_names))
    if with_elements:
        blocks.append(np.atleast_2d(sol.element_totals))
        headers += list(defects.element_names)
    blocks += [_column(conditions.EvT_equilibrium, rows), _column(conditions.EcT_equilibrium, rows),
               _column(sol.EFn, rows), _column(sol.EFp, rows), _column(sol.Nd, rows), _column(sol.Na, rows),
               _column(sol.n, rows), _column(sol.p, rows), _column(sol.sth1, rows), _column(sol.sth2, rows)]
    headers += ['Ev(T) (eV)', 'Ec(T) (eV)', 'Efn(eV)', 'Efp (eV)', 'Nd (#/cm3)', 'Na (#/cm3)', 'n (#/cm3)', 'p (#/cm3)',
                'sth1 (#/cm3)', 'sth2 (#/cm3)']
    values = np.atleast_2d(sol[quantity])[:, columns]
    names = defects.defect_names if quantity == 'defects' else defects.cs_names
    blocks.append(values)
    headers += [names[i] for i in columns]
    return headers, np.hstack(blocks)


def save_equilibrium_outputs(equilib_sol, conditions, defects, fullquench_sol=None):
    """Writes the equilibrium solution: element totals, defects and chargestates
    (all, or those above conditions.save_min with save_files_flag 'Sig_Only'),
    grouped defects (defect_group_flag 'On', needs the full quench too), and
    the solution as JSON."""
    folder = conditions.get('save_pname', os.getcwd())
    path = lambda name: os.path.join(folder, name)  # noqa: E731
    _write_table(path(conditions.elements_save_fname), ['T_equilibrium (K)'] + list(defects.element_names),
                 np.column_stack([equilib_sol.T_equilibrium, equilib_sol.element_totals]))
    print('wrote element total concentrations to text file')
    if conditions.get('defect_group_flag', 'Off') == 'On':
        if fullquench_sol is None:
            raise ValueError('defect_group_flag On: give the full quench solution too')
        grouping = load_grouping(os.path.join(conditions.get('defect_grouping_pname', ''), conditions.defect_grouping_fname))
        grouped = group_defects(equilib_sol.defects, grouping)
        headers = ['T_equilibrium (K)', 'n equilib (#/cm3)', 'p equilib (#/cm3)', 'STH equilib (#/cm3)', 'n quench (#/cm3)',
                   'p quench (#/cm3)', 'STH quench (#/cm3)'] + list(grouping.group_names)
        table = np.column_stack([equilib_sol.T_equilibrium, equilib_sol.n, equilib_sol.p, equilib_sol.sth1 + equilib_sol.sth2,
                                 fullquench_sol.n, fullquench_sol.p, fullquench_sol.sth1 + fullquench_sol.sth2, grouped])
        _write_table(path(conditions.grouping_save_fname), headers, table)
    _save_tables(equilib_sol, conditions, defects, conditions.equilib_save_fname, True)
    print('Wrote equilibrium dark solution to text files')
    save_json(path(conditions.equilib_save_fname + '.json'),
              Struct(equilib_dark_sol=equilib_sol, conditions=conditions), 'pyKROGER equilibrium solution')
    print('Wrote equilibrium dark solution to .json file')


def save_fullquench_outputs(fullquench_sol, equilib_sol, conditions, defects):
    """Writes the full-quench solution (defects and chargestates) and the solution as JSON."""
    rows = np.atleast_1d(fullquench_sol.T_equilibrium).size
    fullquench_sol.element_bal_err = np.zeros(rows)
    fullquench_sol.tot_bal_err = np.zeros(rows)
    fullquench_sol.mu = np.zeros(np.shape(equilib_sol.mu))
    _save_tables(fullquench_sol, conditions, defects, conditions.fullquench_save_fname, False)
    print('Wrote full quench dark solution as text files')
    folder = conditions.get('save_pname', os.getcwd())
    save_json(os.path.join(folder, conditions.fullquench_save_fname + '.json'),
              Struct(fullquench_dark_sol=fullquench_sol, conditions=conditions), 'pyKROGER full-quench solution')
    print('Wrote full quench dark solution to .json file')


def _save_tables(sol, conditions, defects, root, with_elements):
    folder = conditions.get('save_pname', os.getcwd())
    mode = conditions.get('save_files_flag', 'Sig_Only')
    for quantity, label in (('defects', 'defects'), ('cs', 'chargestates')):
        values = np.atleast_2d(sol[quantity])
        if mode == 'All':
            columns = list(range(values.shape[1]))
            suffix = '_all_' + label
            elements = with_elements
        else:
            columns = list(np.flatnonzero(values.max(axis=0) >= conditions.get('save_min', 1e12)))
            suffix = '_sig_' + label
            elements = False
        headers, table = _solution_table(sol, conditions, defects, quantity, elements, columns, not with_elements)
        _write_table(os.path.join(folder, root + suffix), headers, table)


def plot_outputs(equilib_sol, fullquench_sol, conditions, defects, show=False):
    """The KROGER result figures (matplotlib): formation energies at the
    first T, defects and chargestates vs T (equilibrium and quench), Fermi
    levels with band edges.  Returns the list of figures."""
    import matplotlib.pyplot as plt
    figures = []
    T = np.atleast_1d(conditions.T_equilibrium)
    lo = conditions.get('plot_log10_min', 12)
    hi = conditions.get('plot_log10_max', 20)
    with np.errstate(divide='ignore'):
        log = np.log10

        fig, ax = plt.subplots(num='formation energies')
        EF = np.linspace(0, conditions.EgRef, 101)
        dH0 = np.asarray(defects.cs_Eform) - np.asarray(defects.cs_dm) @ np.atleast_2d(conditions.muT_equilibrium)[0]
        for i in range(int(defects.num_cs)):
            ax.plot(EF, dH0[i] + defects.cs_q[i] * EF, label=defects.cs_names[i])
        ax.set_xlabel('EF (eV)')
        ax.set_ylabel('Formation enthalpy (eV)')
        ax.set_title(f'Formation enthalpies at the chemical potentials of {T[0]:g} K')
        figures.append(fig)

        for quantity, names, title in (('defects', defects.defect_names, 'defects'), ('cs', defects.cs_names, 'chargestates')):
            for stage, sol in (('equilibrium', equilib_sol), ('full quench', fullquench_sol)):
                fig, ax = plt.subplots(num=f'{title} {stage}')
                ax.plot(T, log(equilib_sol.n), 'o', color='r', label='n equilib')
                ax.plot(T, log(equilib_sol.p), 'o', color='b', label='p equilib')
                if conditions.get('sth_flag', 0) == 1:
                    ax.plot(T, log(equilib_sol.sth1), 'o', color='g', label='sth1 equilib')
                    ax.plot(T, log(equilib_sol.sth2), 'o', color='g', label='sth2 equilib')
                ax.plot(T, log(np.abs(np.asarray(equilib_sol.Nd) - np.asarray(equilib_sol.Na))), 'k-', label='|Nd-Na|')
                ax.plot(T, log(fullquench_sol.n), 'o', mfc='none', color='r', label='n quench')
                ax.plot(T, log(fullquench_sol.p), 'o', mfc='none', color='b', label='p quench')
                values = np.atleast_2d(sol[quantity])
                for i in range(values.shape[1]):
                    if np.max(log(values[:, i])) >= lo:
                        ax.plot(T, log(values[:, i]), '-' if stage == 'equilibrium' else '--', label=names[i])
                ax.set_ylim(lo, hi)
                ax.set_xlim(T.min(), T.max())
                ax.set_xlabel('Equilibrium T (K)')
                ax.set_ylabel('log10 concentration (cm$^{-3}$)')
                ax.set_title(f'{title} at {stage}')
                ax.legend(fontsize='x-small', ncol=2)
                figures.append(fig)

        fig, ax = plt.subplots(num='Fermi level')
        ax.plot(T, equilib_sol.EFn, 'r-', label='EF(T equilib)')
        ax.plot(T, fullquench_sol.EFn, 'r--', label='EF(T quench)')
        if conditions.T_dep_bands_flag == 'On':
            ax.plot(T, conditions.EcT_equilibrium, 'k-', label='Ec(T equilib)')
            ax.plot(T, conditions.EvT_equilibrium, 'k-', label='Ev(T equilib)')
        ax.plot(T, conditions.EcRef * np.ones(T.size), 'k--', label='Ec ref')
        ax.plot(T, conditions.EvRef * np.ones(T.size), 'k--', label='Ev ref')
        ax.set_xlabel('Equilibrium T (K)')
        ax.set_ylabel('Energy (eV)')
        ax.legend()
        figures.append(fig)
    if show:
        plt.show()
    return figures

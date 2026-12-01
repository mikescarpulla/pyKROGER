"""Element totals and stoichiometry of a KROGER solution (MATLAB: core/calc_stoich.m)."""

import numpy as np


def calc_stoich(solution, conditions, defects):
    """Element totals and stoichiometry of a solution, for any material.

    Returns ``(ratio_stoich, element_totals)``:
      element_totals (rows of solution.cs x num_elements, cm^-3): atoms of
          every element (sum over chargestates of cs_dm*concentration) plus
          the atoms of the perfect host lattice for the host elements
      ratio_stoich: [x, N_1/n_FU, N_2/n_FU, ...] with N_k the totals of the
          host elements, n_FU the formula-unit density and x the fraction of
          the last host element among all host atoms (O/(Ga+O) in Ga2O3)
    The host crystal is described in conditions::

        conditions.host_element_names = ['Ga', 'O']
        conditions.host_element_sites = [[0, 1], [2, 3, 4]]   # 0-based

    (sublattice indices into conditions.num_sites, one atom per formula unit
    each).  Without these fields only the defect contributions are returned
    and ratio_stoich is NaN.
    """
    cs = np.atleast_2d(solution.cs)
    element_totals = cs @ np.asarray(defects.cs_dm, dtype=float)
    num_rows = element_totals.shape[0]
    if 'host_element_names' not in conditions or 'host_element_sites' not in conditions:
        return np.full((num_rows, 1), np.nan), element_totals
    element_names = list(defects.element_names)
    num_sites = np.asarray(conditions.num_sites, dtype=float).ravel()
    host_names = list(conditions.host_element_names)
    host_totals = np.zeros((num_rows, len(host_names)))
    all_sites = []
    for k, name in enumerate(host_names):
        if name not in element_names:
            raise ValueError(f'calc_stoich: host element {name} is not in the defect database')
        element_index = element_names.index(name)
        sites = list(np.atleast_1d(conditions.host_element_sites[k]).astype(int))
        element_totals[:, element_index] = element_totals[:, element_index] + num_sites[sites].sum()
        host_totals[:, k] = element_totals[:, element_index]
        all_sites.extend(sites)
    n_formula_unit = num_sites[all_sites].mean()
    x_last = host_totals[:, -1] / host_totals.sum(axis=1)
    ratio_stoich = np.column_stack([x_last, host_totals / n_formula_unit])
    return ratio_stoich, element_totals

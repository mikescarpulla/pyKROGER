"""Small problem builders shared by the documentation examples.

The examples must run anywhere, including on the GitHub server that builds
this site, so they do not use the copyrighted G thermochemistry functions.
Instead they set the chemical potentials directly: in beta-Ga2O3,

    2 mu_Ga + 3 mu_O = dH_f(Ga2O3) = -10.22 eV per formula unit

(the value used throughout KROGER, from the same hybrid-functional
calculations as the Varley defect database), with mu_O between the O-rich
limit (mu_O = 0, oxygen in equilibrium with O2) and the Ga-rich limit
(mu_Ga = 0, in equilibrium with liquid Ga).  A real anneal in O2 at pressure
pO2 sits at a T-dependent point between those limits; with the G functions
installed, ``pykroger.materials.ga2o3.default_conditions`` computes it.
"""

import numpy as np

from pykroger.io import load_defects
from pykroger.materials import ga2o3
from pykroger.materials.common import new_conditions, nothing_fixed

DH_GA2O3 = -10.22  # eV per formula unit, mu_Ga2O3 in KROGER's Ga2O3 set-ups


def ga2o3_problem(T_list, mu_O=0.0, impurity_mu=None):
    """A KROGER problem for beta-Ga2O3 with fixed chemical potentials.

    T_list       temperatures (K) at which to solve
    mu_O         oxygen chemical potential (eV), 0 (O-rich) to DH_GA2O3/3 (Ga-rich)
    impurity_mu  dict like {'Sn': -5.7}; every other impurity is absent (mu = -30 eV)

    Returns (conditions, defects).  Everything else follows the Ga2O3 default
    problem: Varley database, Fermi-Dirac carriers, self-trapped holes,
    quantum vibrational entropy, nothing fixed, full quench to 300 K.
    """
    defects = load_defects(ga2o3.DEFAULT_DATABASE)
    conditions = new_conditions(np.atleast_1d(np.asarray(T_list, dtype=float)), defects)
    conditions.sth_flag = 1
    conditions.E_relax_sth1 = 0.52
    conditions.E_relax_sth2 = 0.53
    conditions.host_element_names = ['Ga', 'O']
    conditions.host_element_sites = [[0, 1], [2, 3, 4]]
    ga2o3.set_material_conditions(conditions, defects)
    set_mu_O(conditions, defects, mu_O)
    for element, mu in (impurity_mu or {}).items():
        conditions.muT_equilibrium[:, element_index(defects, element)] = mu
    nothing_fixed(conditions, defects)
    return conditions, defects


def set_mu_O(conditions, defects, mu_O):
    """Sets mu_O at every temperature and mu_Ga from 2 mu_Ga + 3 mu_O = DH_GA2O3."""
    if 'muT_equilibrium' not in conditions or conditions.muT_equilibrium is None:
        conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
    conditions.muT_equilibrium = np.asarray(conditions.muT_equilibrium, dtype=float)
    if conditions.muT_equilibrium.shape != (conditions.num_T_equilibrium, defects.num_elements):
        conditions.muT_equilibrium = -30 * np.ones((conditions.num_T_equilibrium, defects.num_elements))
    conditions.muT_equilibrium[:, element_index(defects, 'O')] = mu_O
    conditions.muT_equilibrium[:, element_index(defects, 'Ga')] = (DH_GA2O3 - 3 * mu_O) / 2
    return conditions


def element_index(defects, element):
    """0-based column of an element in mu and element-total arrays."""
    return list(defects.element_names).index(element)


def defect_index(defects, name):
    """0-based row of a defect, by its name in the database (e.g. 'V_{GaI}')."""
    return list(defects.defect_names).index(name)


def element_totals(solution, defects):
    """Atoms of each element per cm^3 held in defects (rows: T, columns: elements)."""
    return np.asarray(solution.cs) @ np.asarray(defects.cs_dm)

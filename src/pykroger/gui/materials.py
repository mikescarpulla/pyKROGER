"""The materials the KROGER windows know (MATLAB: core/KROGER_materials.m).

This list is the one place where a material is connected to the GUI: to add
one, write its set-up functions and add an entry.  Each entry (a Struct):
  name                 shown in the GUI
  data_folder          folder of src/pykroger/data with its defect databases
  equilibrium_setup    function (T_list, database_file) -> (conditions, defects),
                       a complete 0D KROGER problem
  default_database     defect database of the 0D problem
  default_T            default equilibrium temperatures (an expression)
  group_names, group_patterns   default defect groups (regular expressions
                       on the defect names, loops.defect_groups_from_patterns)
  variables            material settings that change more than one field,
                       usable as a single setting or a loop variable: Structs
                       with name, units, apply (conditions = f(conditions,
                       defects, value)), default_value, default_values
  kinetic_setup        function () -> (conditions, defects, rxns[, precips])
                       for KROGER.SQ, KROGER.DK and KROGER.D3RP1D; None = none
  ambient_mu_function  ambient of the kinetic codes (a registered name);
                       '' = the one set by kinetic_setup
  ambient_description  what the ambient value is (shown in the GUI)
  default_ambient      default ambient value (an expression)
  closed_element_names elements that cannot leave or enter through surfaces
                       in the kinetic codes, and closed_element_totals (cm^-3)
  dbt_params           function returning the dbt optics params (illumination
                       in KROGER.DK); None = none
"""

from ..struct import Struct


def kroger_materials():
    """The list of material entries (see the module help)."""
    from ..d3rp import ga2o3 as d3rp_ga2o3
    from ..materials import cdte, ga2o3
    materials = []
    materials.append(Struct(
        name='beta-Ga2O3',
        data_folder='Ga2O3',
        equilibrium_setup=ga2o3.default_conditions,
        default_database='Ga2O3_Varley_all_defects_new_092724.json',
        default_T='2100:-200:500',
        group_names=['V_Ga', 'V_Ga-V_O', 'V_O'],
        group_patterns=[r'^V_\{Ga[^-]*$', r'^V_\{Ga.*-.*V_\{O', r'^V_\{O[^-]*$'],
        variables=[Struct(name='pO2', units='atm', apply=ga2o3.set_pO2, default_value='1', default_values='logspace(-8, 0, 5)')],
        kinetic_setup=d3rp_ga2o3.setup,
        ambient_mu_function='D3RP_Ga2O3_ambient_mu',
        ambient_description='pO2 of the ambient (atm)',
        default_ambient='1',
        closed_element_names=['Sn'],
        closed_element_totals=[1e18],
        dbt_params=None))
    materials.append(Struct(
        name='CdTe',
        data_folder='CdTe',
        equilibrium_setup=cdte.default_conditions,
        default_database='CdTe_Intuon_natives.json',
        default_T='1173',
        group_names=[],
        group_patterns=[],
        variables=[Struct(name='[Te]/([Te]+[Cd])', units='', apply=cdte.set_stoichiometry, default_value='0.5',
                          default_values='0.5 + (-2:2)*1e-5')],
        kinetic_setup=cdte.kinetic_setup,
        ambient_mu_function='D3RP_constant_ambient_mu',
        ambient_description='[mu_Cd mu_Te] of the ambient (eV)',
        default_ambient='[-0.9 0]',
        closed_element_names=[],
        closed_element_totals=[],
        dbt_params=cdte.dbt_params))
    return materials


def material_by_name(name):
    """The entry of a material by its name, or None."""
    for material in kroger_materials():
        if material.name == name:
            return material
    return None


def kinetic_problem(material):
    """(conditions, defects, rxns, precips) of a material's kinetic set-up (precips None without)."""
    out = material.kinetic_setup()
    if len(out) >= 4:
        return out[0], out[1], out[2], out[3]
    return out[0], out[1], out[2], None

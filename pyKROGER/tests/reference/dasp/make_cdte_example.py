"""Writes the DASP-format example run folder CdTe_example/ used by tests/test_dasp_import.py.

DASP is commercial and no DASP output is public, so the example is made in
the formats the DASP manual documents (DefectParams.txt, dasp.in, TSC
stable_recalc_2d.out, POSCAR) from the doped CdTe example
(reference/doped/CdTe_LZ_extract.json: doped's own formation energies,
degeneracies and site densities; where doped's site density differs
between charge states of one defect, the ratio is put into DASP's
degeneracy factor, since DASP has one Nsites per defect), with DASP's names (V_Cd1, Cd_Te1,
Te_i-1, ...).  Three made-up Cl entries are added (Cl_Te1, Cl_i-1 and the
complex V_Cd1+Cl_Te1, bound by 0.5 eV against V_Cd^{2-} + Cl_Te^{+}) so
the complex step has something to do; Cl's chemical potential is left out
of the TSC file, as DASP's 2D files leave out a dopant.  p1 and p2 are
points 2 (Cd-rich) and 3 (Te-rich) of the TSC file (ddc_path = 2 3).

    python make_cdte_example.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DOPED = os.path.join(HERE, '..', 'doped', 'CdTe_LZ_extract.json')
OUT = os.path.join(HERE, 'CdTe_example')
NAMES = {'v_Cd': 'V_Cd1', 'v_Te': 'V_Te1', 'Cd_Te': 'Cd_Te1', 'Te_Cd': 'Te_Cd1', 'Cd_i_Td_Cd2.83': 'Cd_i-1',
         'Cd_i_Td_Te2.83': 'Cd_i-2', 'Te_i_Td_Te2.83_a': 'Te_i-1', 'Te_i_Td_Te2.83_b': 'Te_i-2'}
ORDER = (1, 2, 3, 4, -1, -2, -3, -4)
MU_CL = -1.5


def line(name, sites, states, mu1, mu2, changes):
    """A DefectParams.txt defect line from {q: (Eform at EF = VBM and mu = 0, g)}."""
    if 0 in states:
        E0, g0 = states[0]
        g0_text = f'{g0:g}'
    else:
        E0 = min(E for E, _g in states.values())
        g0_text = 'x'
    tokens = [name, f'{sites:.6e}', g0_text]
    for q in ORDER:
        if q in states:
            E, g = states[q]
            tokens += [f'{(E0 - E) / q:.6f}', f'{g:g}']
        else:
            tokens += ['x', 'x']
    shift1 = sum(n * mu1[e] for e, n in changes.items())
    shift2 = sum(n * mu2[e] for e, n in changes.items())
    tokens += [f'{E0 - shift1:.6f}', f'{E0 - shift2:.6f}']
    return ' '.join(tokens)


def main():
    with open(DOPED, encoding='utf-8') as handle:
        x = json.load(handle)
    host = x['host']
    refs = host['el_refs']
    mu1 = dict(host['chempot_limits']['Cd-CdTe'], Cl=MU_CL)
    mu2 = dict(host['chempot_limits']['CdTe-Te'], Cl=MU_CL)
    os.makedirs(os.path.join(OUT, 'ddc'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'tsc', '2d-figures'), exist_ok=True)
    defects = {}
    for entry in x['entries']:
        name = NAMES[entry['group']]
        E = entry['E_abs_mu0_eV'] - sum(n * refs[e] for e, n in entry['element_changes'].items())
        item = defects.setdefault(name, {'sites': entry['site_density_cm3'], 'states': {},
                                         'changes': entry['element_changes']})
        # DASP has one Nsites per defect; doped's site density can differ between charge states (Te_i), so the
        # ratio goes into g_q and N = Nsites g_q exp(-dE/kT) stays doped's
        g = entry['spin_degeneracy'] * entry['orientational_degeneracy'] * entry['site_density_cm3'] / item['sites']
        item['states'][entry['charge']] = (E, g)
    sites = host['sites'][0]['density_cm3']
    defects['Cl_Te1'] = {'sites': sites, 'states': {0: (1.0, 2.0), 1: (1.0 - 1.3, 1.0)}, 'changes': {'Cl': 1, 'Te': -1}}
    defects['Cl_i-1'] = {'sites': sites, 'states': {0: (2.6, 2.0), -1: (2.6 + 0.4, 1.0)}, 'changes': {'Cl': 1}}
    vcd = defects['V_Cd1']['states']
    cl = defects['Cl_Te1']['states']
    defects['V_Cd1+Cl_Te1'] = {'sites': 4 * sites, 'states': {-1: (vcd[-2][0] + cl[1][0] - 0.5, 1.0),
                                                              0: (vcd[-1][0] + cl[1][0] - 0.4, 2.0)},
                               'changes': {'Cd': -1, 'Cl': 1, 'Te': -1}}
    gap = host['band_gap_eV']
    me = (host['dos']['Nc_300K_cm3'] / 2.50945e19) ** (2 / 3)
    mh = (host['dos']['Nv_300K_cm3'] / 2.50945e19) ** (2 / 3)
    with open(os.path.join(OUT, 'ddc', 'DefectParams.txt'), 'w', encoding='utf-8') as handle:
        handle.write('1000 300\n')
        handle.write(f'{me:.6f} {mh:.6f}\n')
        handle.write(f'{gap:.6f}\n')
        for name, item in defects.items():
            handle.write(line(name, item['sites'], item['states'], mu1, mu2, item['changes']) + '\n')
    with open(os.path.join(OUT, 'tsc', '2d-figures', 'stable_recalc_2d.out'), 'w', encoding='utf-8') as handle:
        handle.write('Cd Te\n------- -------\n')
        middle = 0.5 * mu1['Te']
        for point in ((middle, middle), (mu1['Cd'], mu1['Te']), (mu2['Cd'], mu2['Te'])):
            handle.write(f'{point[0]:.6f} {point[1]:.6f}\n')
    with open(os.path.join(OUT, 'dasp.in'), 'w', encoding='utf-8') as handle:
        handle.write('# DASP-format example made by make_cdte_example.py from the doped CdTe example\n'
                     'level = 2\ncorrection = LZ\nepsilon = 9.13\ndoping = T\nimpurity = Cl\n'
                     'ddc_temperature = 1000 300\n'
                     f'ddc_mass = {me:.6f} {mh:.6f}\nddc_path = 2 3\n')
    a = (4 * host['primitive_volume_A3']) ** (1 / 3)
    with open(os.path.join(OUT, 'POSCAR'), 'w', encoding='utf-8') as handle:
        handle.write(f'CdTe primitive cell\n1.0\n0 {a / 2:.8f} {a / 2:.8f}\n{a / 2:.8f} 0 {a / 2:.8f}\n'
                     f'{a / 2:.8f} {a / 2:.8f} 0\nCd Te\n1 1\nDirect\n0 0 0\n0.25 0.25 0.25\n')


if __name__ == '__main__':
    main()

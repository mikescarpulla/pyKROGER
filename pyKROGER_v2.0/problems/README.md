# Problems

Research calculations whose results are reported, not checked against
tolerances (the checks are in `examples/` and `tests/`).  Each has a MATLAB
twin of the same name in the KROGER repository (`problems/`).

| Script | What it does |
|---|---|
| `ag_tid_sim/` | A beta-Ga2O3 Schottky diode (7 um at 1e16 cm^-3 on 2 um at 5e18 cm^-3, 300 K) ramped to -100 V and struck by a heavy ion (5e18 cm^-3 electron-hole pairs through the structure), followed to 1e6 s by pyKROGER.D3RP1D-TD; the problem is the plain-text file `Ag_TID_sim_problem.json`, the same file as in KROGER (`ag_tid_sim_run.py`; databases from `ag_tid_sim_build_databases.py`); versions 2-6, `Ag_TID_sim_v<n>_problem.json`, from `ag_tid_sim_v<n>_make_problem.py`, run by `ag_tid_sim_v<n>_run.py`. |
| `ga2o3_thick_wafer_kinetics.py` | A 600 um beta-Ga2O3 wafer cut on (001), annealed by KROGER.D3RP1D at 1273 K in 1 atm O2 for 1e7 s (the anneal of `examples/E11`, which uses a 10 um wafer), from two uniform initial states: (1) 3e18 cm^-3 Sn and 2e16 cm^-3 Ga vacancies; (2) the same plus `ADDED_DIVACANCIES` V_Ga-V_O divacancies (1e17 cm^-3 of V_Ga1,ib-V_O1, the database's only V_Ga-V_O complex). |

## Ga2O3 thick-wafer kinetics

The settings are at the top of the script (`THICKNESS_UM`, `SN_TOTAL`,
`GA_VACANCIES`, `ADDED_DIVACANCIES`, `DIVACANCY_NAME`, `SCENARIOS`,
`MAKE_PLOTS`).  Each initial state is the local equilibrium at the anneal
temperature of the given defect totals: KROGER.EQ with the Ga, O and Sn defect
totals fixed (Sn_Ga counts as a Ga deficit of one and an Sn excess of one, a Ga
vacancy as a Ga deficit of one, a divacancy as a deficit of one Ga and one O).
This spreads the Ga vacancies over the split configurations and the V_Ga-Sn_Ga
pairs.  In scenario 2 the divacancies are held at their total in that
calculation (KROGER.EQ `fixed_defects`), so only their charge states follow
local equilibrium; `conditions.init_mode = 'user'` then starts the anneal from
it.

For each scenario the script prints, at the wafer centre, the change over the
last output interval, the comparison with equilibrium with the ambient (Sn
fixed) and with local equilibrium at the local Ga, O and Sn content, the
largest defect families, the depth of the V_Ga in-diffusion front and of the
layer healed of O vacancies, the divacancies at the surface and the centre,
and saves the result
(`Ga2O3_thick_wafer_kinetics_scenario<n>.json`).  It needs the G
thermochemistry functions of Ga2O3, Ga and O2 and takes 13-19 min per
scenario in Python.

Results with the December 2026 database (Python, 754 and 738 steps):

- Both scenarios: the Ga vacancies diffuse in from the surfaces (Lee et al.'s
  V_Ga diffusivity, 2.1e-6 cm^2/s normal to (001) at 1273 K) and reach their
  ambient equilibrium through the whole 600 um wafer by 1e7 s: 1.0e18 cm^-3
  in all forms at the centre (from 2e16), mostly V_Ga1,ic and V_Ga-Sn_Ga
  pairs, which compensate part of the Sn (Ec - EF = 1.03 eV at the centre,
  from 0.37-0.38 eV).  The surfaces advance 7.7 nm (7.4 nm in scenario 2).
- Scenario 1: O vacancies diffuse in slowly from the surfaces (neutral V_O
  migrate over 2.6 eV); at the centre they are still 1.4e12 cm^-3 at 1e7 s
  against 8.6e13 in ambient equilibrium.
- Scenario 2: the divacancies stay.  At the centre V_Ga1,ib-V_O1 is still
  1.0e17 cm^-3 at 1e7 s, which is also its local-equilibrium value at the
  centre's Ga and O content (the extra vacancies stay bound as divacancies),
  against 8.6e13 in ambient equilibrium.  Only a 0.11 um layer at each
  surface has lost them (1.1e14 cm^-3 at the surface); a parabolic front
  would need ~7e13 s to reach the centre.  The Ga-vacancy total at the
  centre (1.06e18 cm^-3) includes the divacancies.  The free O vacancies at
  the centre are still rising towards local equilibrium (V_O2 2.1e11 against
  5.9e11 cm^-3): holding the divacancies at exactly 1e17 in the initial
  state leaves the free V_O a little below it.

## Ag_TID_sim

`ag_tid_sim/Ag_TID_sim_problem.json` holds the whole problem (pykroger.d3rp.problem; the MATLAB twin in KROGER `problems/Ag_TID_sim/` runs the same file). `python ag_tid_sim_run.py` runs it and saves each stage as `Ag_TID_sim_stage<k>.json`. The databases (`Ag_TID_sim_defects.json`, `Ag_TID_sim_rxns.json`, KROGER JSON) are a simplified copy of the Ga2O3 D3RP databases: e-, h+, STH1 and an anonymous midgap donor D_mid (total 0 here), with h+ -> STH1 at 1e12 s^-1 and STH1 + e- at sigma = 1e-18 cm^2. Results and limits: KROGER `problems/README_problems.md` (Python 266 + 2483 steps, 2.5 min): 92 % of the pairs recombine as STH1 + e- by 1 us; 7.7 % reach the Schottky contact as STH1 (the charge through the circuit) and leave into the metal over ~0.6-6 s.

Version 2 (`ag_tid_sim_v2_make_problem.py` writes `Ag_TID_sim_v2_problem.json` and `Ag_TID_sim_v2_rxns.json` from the v1 files; `python ag_tid_sim_v2_run.py` saves `Ag_TID_sim_v2_stage<k>.json`): STH1 mobility 1e-5 cm2/Vs, Schottky-contact surface recombination velocities 1e7 (e-), 10 (h+) and 1 cm/s (STH1), and self-trapping h+ -> STH1 at 1e9 s^-1 (1000 times slower; detrapping by detailed balance). Results (Python 266 + 2125 steps, 2.4 min; KROGER `problems/README_problems.md`): the holes stay free for ~1 ns; those in the top ~0.5 um drift to the contact (most of the 6.7 % that pass through the circuit, in the first ns) and leave into the metal as h+ and then STH1 by ~1 us; 92.7 % recombine as STH1 + e-; no hole is left after ~1 ms.

Versions 3-6 (`ag_tid_sim_v<n>_make_problem.py`, each from the version before; `ag_tid_sim_v<n>_run.py`): v3 = v2 with self-trapping at 1e12 s^-1 and STH1 + e- at sigma = 1e-21 cm2 (v1's fates, with the bulk timeline slowed 1000 times); v4 = v3 with 1e15 cm^-3 of a midgap acceptor A_mid (sigma 1e-21 cm2 for e-, 1e-15 cm2 for h+; it leaves 2.7e9 cm^-2 of neutral traps near the contact); v5 = v3 with the band-hole Schottky velocity at 0.1 cm/s (the same as v3); v6 = v5 with immobile STH1 and no STH1 exit (97.8 % recombine; 2.2 % gather at the contact by detrapping and drift and leave as free holes over ~100-600 s). Results: KROGER `problems/README_problems.md`.

Version 7 (`ag_tid_sim_v7_make_problem.py`, `ag_tid_sim_v7_run.py`): v6 with the STH1 level at 0.69 eV, the band-hole Schottky velocity at 10 cm/s, the ion pairs from 10 nm below the contact (the first version, Dec 13: from 1 um), 0.1 nm contact cells, outputs every 30 s to 1 h and the Schottky reverse leakage at every output. With the pairs from 10 nm it runs practically as v8, with no rise. In the first version the leakage rose for 16 min to 3.46e-8 A/cm2 and fell over the next ~10 min, as the trapped-hole cloud moved in from ~1 um and then landed at the metal. Results: KROGER `problems/README_problems.md`.

Version 8 (`ag_tid_sim_v8_make_problem.py`, `ag_tid_sim_v8_run.py`): v7 with the ion pairs added over the whole 9 um, from the contact. No rise: the holes made next to the metal reach it at once, the field at the contact goes to 11 MV/cm and the computed leakage starts very high and only decays. Results: KROGER `problems/README_problems.md`.

Versions 9 and 10 (`ag_tid_sim_v9_make_problem.py` from v7, `ag_tid_sim_v10_make_problem.py` from v8; `ag_tid_sim_v<n>_run.py`): the self-consistent Schottky barrier current (velocity saturation, electrons v_sat = 1e7 cm/s from Ghosh and Singisetti, J. Appl. Phys. 122, 035702 (2017), doi:10.1063/1.4986174; the thermionic contact; the tunneling current fed back into the solver; 1 ohm series resistance on 1 cm2). The current is held near 90 A/cm2 by the series resistance to ~6 ms after the strike, then falls steadily (v9: 12 A/cm2 at 0.63 s, 4.8e-3 at 40 s, 9.2e-12 at 6 min), with no rise minutes later. Results: KROGER `problems/README_problems.md`.

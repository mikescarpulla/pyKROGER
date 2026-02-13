import numpy as np
import Ga2O3_chemical_potentials as Ga2O3_chemical_potentials
import Ga_equilib_vap_pres as Ga_equilib_vap_pres

def Ga_O_chem_potentials_from_conditions(conditions):
    # This function handles setting the Ga and O chemical potentials for the
    # host material Ga2O3. It takes in the whole conditions dictionary and
    # returns the mu_Ga and mu_O vectors for the requested conditions.
    # Note: The conditions variable has to contain some but not all of its full suite of keys —
    # only those sub-parts called herein are needed.

    # Handle chemical potentials of O and Ga

    if conditions['T_dep_mu_flag'] == 'Off':  # T independent mu values
        # %%% Constant chemical potentials
        conditions['mu_Ga2O3'] = -10.26  # Formation energy of Ga2O3 calc by Joel

        print('using T-independent chemical potentials')

        if conditions['mu_conditions_flag'] == 'O-rich':
            mu_O = 0
            mu_Ga = conditions['mu_Ga2O3'] / 2

        elif conditions['mu_conditions_flag'] == 'Ga-rich':
            mu_Ga = 0
            mu_O = conditions['mu_Ga2O3'] / 3

        else:
            raise ValueError('Using T-independent mu values, conditions["mu_conditions_flag"] should be "O-rich" or "Ga-rich"')

        # User will need to commit these to the conditions variable in the main script
        mu_Ga = np.ones(len(conditions['T_equilibrium'])) * mu_Ga
        mu_O = np.ones(len(conditions['T_equilibrium'])) * mu_O

    elif conditions['T_dep_mu_flag'] == 'On':  # T dependent chemical potentials from Zinkevich & Adlinger paper for the O and Ga
        print('using T-dependent chemical potentials')

        if conditions['mu_conditions_flag'] == 'pO2-variable':  # Equilibrium with pO2 set to arbitrary value. You must also set pO2.
            conditions['pGa_vap'] = 0
            conditions['pGa2O_vap'] = 0
            conditions['pGaO_vap'] = 0
            if not conditions.get('pO2'):
                raise ValueError("If using conditions['mu_conditions_flag'] = 'pO2-variable', user must specify a pO2")

        elif conditions['mu_conditions_flag'] == 'pGa_vap-variable':  # Equilibrium with Ga_vapor. Must also specify pGa_vap.
            conditions['pO2'] = 0
            conditions['pGa2O_vap'] = 0
            conditions['pGaO_vap'] = 0
            if not conditions.get('pGa_vap'):
                raise ValueError("If using conditions['mu_conditions_flag'] = 'pGa_vap-variable', user must specify a pGa_vap")

        elif conditions['mu_conditions_flag'] == 'O2-1atm':  # Equilibrium with O2 at pO2 = 1 atm
            conditions['pGa_vap'] = 0
            conditions['pGa2O_vap'] = 0
            conditions['pGaO_vap'] = 0
            conditions['P_units'] = 'atm'  # This scenario overrides any earlier setting of pressure units.
            conditions['pO2'] = 1

        elif conditions['mu_conditions_flag'] == 'Ga_equilib_vap_pressure':  # Equilibrium vapor pressure of Ga over Ga
            conditions['pGa2O_vap'] = 0
            conditions['pGaO_vap'] = 0
            conditions['pO2'] = 0
            conditions['pGa_vap'] = Ga_equilib_vap_pres(conditions['T_equilibrium'], conditions['P_units'])

        elif conditions['mu_conditions_flag'] == 'Ga_ls-rich':  # Equilibrium of Ga2O3 in direct contact with pure liquid or solid Ga
            conditions['pGa_vap'] = 0
            conditions['pGa2O_vap'] = 0
            conditions['pGaO_vap'] = 0
            conditions['pO2'] = 0

        elif conditions['mu_conditions_flag'] == 'pGa2O_vap-variable':  # Equilibrium of Ga2O3 in contact with a specified p_Ga2O
            conditions['pGa_vap'] = 0
            conditions['pGaO_vap'] = 0
            conditions['pO2'] = 0
            if not conditions.get('pGa2O_vap'):
                raise ValueError("If using conditions['mu_conditions_flag'] = 'pGa2O_vap-variable', user must specify a pGa2O")

        elif conditions['mu_conditions_flag'] == 'pGaO_vap-variable':  # Equilibrium of Ga2O3 in contact with a specified p_GaO
            conditions['pGa_vap'] = 0
            conditions['pGa2O_vap'] = 0
            conditions['pO2'] = 0
            if not conditions.get('pGaO_vap'):
                raise ValueError("If using conditions['mu_conditions_flag'] = 'pGaO_vap-variable', user must specify a pGaO")

        # elif conditions['mu_conditions_flag'] == 'Ga2O-O2-Ga2O3_equilibrium':
        #     conditions['pGa_vap'] = 0
        #     conditions['pGa2O'] = 0
        #     conditions['pGaO'] = 0
        #     conditions['pO2'] = 0

        # elif conditions['mu_conditions_flag'] == 'GaO-O2-Ga2O3_equilibrium':
        #     conditions['pGa_vap'] = 0
        #     conditions['pGa2O'] = 0
        #     conditions['pGaO'] = 0
        #     conditions['pO2'] = 0

        # elif manual case to allow growth or etching

        # Given the scenario and inputs, calculate the Ga and O chemical potentials
        # mu_Ga, mu_O = Ga2O3_chemical_potentials(T_equilibrium, P_tot, pGa_vap, pO2, pGa2O, pGaO, P_units, mu_conditions_flag)
        mu_Ga, mu_O = Ga2O3_chemical_potentials(conditions)

    else:
        raise ValueError('Using T dependent chemical potentials, conditions["mu_conditions_flag"] must be Ga-rich, O-rich, Ga2O, O-variable, or manual until other things are implemented.')

    return mu_Ga, mu_O

# % Debugging plot (disabled)
# % if strcmp(plot11_yes_no,'yes') ||strcmp(plot11_yes_no,'y')
# %
# % % Make a plot of chem potentials
# %     [mu_Ga_O2_1atm, mu_O_O2_1atm] = Ga2O3_chemical_potentials(conditions.T_equilibrium, 1, 0, 1, 0, 0, 'atm','O2-1atm');
# %     [mu_Ga_pureGa, mu_O_pureGa] = Ga2O3_chemical_potentials(conditions.T_equilibrium, 1, 0, 0, 0, 0, 'atm','Ga_ls-rich');
# %     [mu_Ga_Ga_vap_press, mu_O_Ga_vap_press] = Ga2O3_chemical_potentials(conditions.T_equilibrium, 1, 0, 0, 0, 0, 'atm','Ga_equilib_vap_pressure');
# %
# %     figure(11)
# %     clf
# %     hold on
# %     f11line(1) = plot(conditions.T_equilibrium,mu_O,'r-','DisplayName','\mu_{O}');
# %     f11line(2) = plot(conditions.T_equilibrium,mu_Ga,'r--','DisplayName','\mu_{Ga}');
# %     f11line(3) = plot(conditions.T_equilibrium,mu_O_O2_1atm,'k-','DisplayName','\mu_{O} 1 atm O2');
# %     f11line(4) = plot(conditions.T_equilibrium,mu_Ga_O2_1atm,'k--','DisplayName','\mu_{Ga} 1 atm O2');
# %     f11line(5) = plot(conditions.T_equilibrium,mu_O_pureGa,'b-','DisplayName','\mu_{O} direct contact with pure Ga');
# %     f11line(6) = plot(conditions.T_equilibrium,mu_Ga_pureGa,'b--','DisplayName','\mu_{Ga} direct contact with pure Ga');
# %     f11line(7) = plot(conditions.T_equilibrium,mu_O_Ga_vap_press,'m-','DisplayName','\mu_{O} Ga equilibrium vapor');
# %     f11line(8) = plot(conditions.T_equilibrium,mu_Ga_Ga_vap_press,'m--','DisplayName','\mu_{Ga} Ga equilibrium vapor');
# %     title('\mu_O and \mu_{Ga} vs T')
# %     xlabel('T (K)')
# %     ylabel('Chemical Potential (eV)')
# %     datacursormode.Enable='on';
# %     for i = 1:8
# %         f11line(i).DataTipTemplate.DataTipRows(end+1) = dataTipTextRow('Series:', repmat({f11line(i).DisplayName}, size(f11line(i).XData)));
# %     end
# %     legend(...)
# %     clear datacursormode f11line i


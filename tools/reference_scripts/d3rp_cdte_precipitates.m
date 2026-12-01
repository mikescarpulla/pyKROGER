% KROGER.D3RP1D with Te precipitates in CdTe (D3RP_CdTe_Te_precipitates_example.m,
% examples/E12) on a 20 um wafer for 10 s
[conditions, defects, rxns, precips] = CdTe_kinetic_setup(true);
conditions.T_anneal = 900;
conditions.init_mode = 'fullquench';
conditions.T_init = 1173;
conditions.ambient_mu_function = 'D3RP_constant_ambient_mu';
conditions.ambient_init = [-0.9 0];
conditions.ambient_left = [-0.9 0];
conditions.ambient_right = [-0.9 0];
conditions.fixed_element_names = {};
conditions.fixed_element_concs = [];
D3RP_Set_Solver_Defaults
conditions.solver.verbose = 0;
conditions.thickness_um = 20;
conditions.mesh_h0_nm = 1;
conditions.mesh_ratio = 1.15;
conditions.mesh_hmax_um = 2;
conditions.symmetry_flag = 'On';
conditions.EFs_ref = 'bulk';
conditions.EFs_left_eV = 0;
conditions.EFs_right_eV = 0;
conditions.surface_exchange_flag = 'Dirichlet';
conditions.surface_velocity_cm_s = 1;
conditions.surface_growth_flag = 'Off';
conditions.t_out = logspace(-6, 1, 8);
precips.N_explicit = 20;
precips.N_max = 1e7;
precips.bin_ratio = 1.5;
m0 = kinetic_network(defects, conditions, conditions.T_anneal, rxns);
precips_cells0 = precips_setup(precips, m0, defects);
seed = zeros(precips_cells0.nz, 1);
kseed = find(precips_cells0.cell_a <= 1000 & precips_cells0.cell_b >= 1000);
seed(kseed) = 1e12;
conditions.precips_init_cells = seed;
conditions.precips_k2_other = 0;
tic;
sol = KROGER.D3RP1D(conditions, defects, rxns, precips);
out.wall_time = toc;
out.t = sol.t;
out.nsteps = sol.nsteps;
out.E_ref = sol.E_ref;
for k = [5 9]
    out.(sprintf('C%d', k)) = sol.prof(k).C;
    out.(sprintf('Cfam%d', k)) = sol.prof(k).Cfam;
    out.(sprintf('psi%d', k)) = sol.prof(k).psi;
    out.(sprintf('precips_number%d', k)) = sol.prof(k).precips_number;
    out.(sprintf('precips_units%d', k)) = sol.prof(k).precips_units;
    out.(sprintf('precips_mean_radius_nm%d', k)) = sol.prof(k).precips_mean_radius_nm;
end
out.depth_um = sol.prof(end).depth_um;
out.areal_fam = sol.areal_fam;
out.element_totals = sol.element_totals;
save('-v7', OUTFILE, '-struct', 'out');

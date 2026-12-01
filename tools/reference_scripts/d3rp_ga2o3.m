% KROGER.D3RP1D: 10 um beta-Ga2O3 wafer (the D3RP_Ga2O3_setup scenario: full
% quench from 2073 K in 0.02 atm O2, anneal at 1273 K in 1 atm O2, anisotropic
% diffusion along (001), surface growth) for 1 s
[conditions, defects, rxns] = D3RP_Ga2O3_setup();
conditions.solver.verbose = 0;
conditions.thickness_um = 10;
conditions.mesh_hmax_um = 0.5;
conditions.t_out = logspace(-9, 0, 10);
tic;
sol = KROGER.D3RP1D(conditions, defects, rxns);
out.wall_time = toc;
out.t = sol.t;
out.nsteps = sol.nsteps;
out.E_ref = sol.E_ref;
out.c_bulk_init = sol.c_bulk_init;
out.EFs_left = sol.EFs_left;
out.mu_surface_left = sol.mu_surface_left;
out.x0_um = sol.prof(1).x_um;
out.C0 = sol.prof(1).C;
out.psi0 = sol.prof(1).psi;
for k = [5 8 11]
    out.(sprintf('x%d_um', k)) = sol.prof(k).x_um;
    out.(sprintf('C%d', k)) = sol.prof(k).C;
    out.(sprintf('Cfam%d', k)) = sol.prof(k).Cfam;
    out.(sprintf('psi%d', k)) = sol.prof(k).psi;
    out.(sprintf('EFn%d', k)) = sol.prof(k).EFn;
    out.(sprintf('mu%d', k)) = sol.prof(k).mu;
end
out.areal_fam = sol.areal_fam;
out.Q_total = sol.Q_total;
out.element_totals = sol.element_totals;
out.growth_L_nm = sol.growth_L_nm;
out.growth_balance_error = sol.growth_balance_error;
save('-v7', OUTFILE, '-struct', 'out');

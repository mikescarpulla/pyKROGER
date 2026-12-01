% KROGER.D3RP1D on a full (floating) 4 um beta-Ga2O3 wafer: different pO2 and
% surface Fermi levels at the two faces, Robin surface exchange, mediated
% diffusion of Sn_Ga by V_Ga2 (site fraction), no surface growth, 10 ms
[conditions, defects, rxns] = D3RP_Ga2O3_setup();
conditions.solver.verbose = 0;
conditions.thickness_um = 4;
conditions.mesh_hmax_um = 0.25;
conditions.ambient_right = 1e-3;
conditions.EFs_right_eV = 0.8;
conditions.surface_exchange_flag = 'Robin';
conditions.surface_velocity_cm_s = 1e-2;
conditions.surface_growth_flag = 'Off';
conditions.mediated_diffusion_flag = 'On';
kSn = find(strncmp(defects.cs_names, 'Sn_{Ga}^', 8));
for k = kSn(:)'
    defects.cs_diffusion_mediator_name{k} = 'V_{Ga2}';
    defects.cs_Do(k) = 0.1;
    defects.cs_Emigration(k) = 1.0;
end
conditions.t_out = logspace(-9, -2, 8);
sol = KROGER.D3RP1D(conditions, defects, rxns);
out.t = sol.t;
out.nsteps = sol.nsteps;
out.E_ref = sol.E_ref;
out.EFs_right = sol.EFs_right;
out.x_um = sol.prof(end).x_um;
for k = [4 9]
    out.(sprintf('C%d', k)) = sol.prof(k).C;
    out.(sprintf('psi%d', k)) = sol.prof(k).psi;
    out.(sprintf('EFn%d', k)) = sol.prof(k).EFn;
end
out.vR = sol.vR;
out.Q_total = sol.Q_total;
out.sigma_L = sol.sigma_L;
out.sigma_R = sol.sigma_R;
out.element_totals = sol.element_totals;
save('-v7', OUTFILE, '-struct', 'out');

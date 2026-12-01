% Ga2O3 default problem (Ga2O3/KROGER_Ga2O3_default_conditions.m): equilibrium and full quench
[conditions, defects] = KROGER_Ga2O3_default_conditions(2100:-200:500, DATABASE('Ga2O3_Varley_all_defects_new_092724'));
a = KROGER.EQ(conditions, defects);
f = KROGER.FQ(a, conditions, defects);
out.EFn = a.EFn; out.n = a.n; out.p = a.p; out.cs = a.cs; out.mu = a.mu; out.dG_defects = a.dG_defects;
out.stoich = a.stoich; out.carrier_conc = a.carrier_conc; out.newton_iterations = a.newton_iterations;
out.fullquench_EFn = f.EFn; out.fullquench_cs = f.cs; out.fullquench_carrier_conc = f.carrier_conc;
save('-v7', OUTFILE, '-struct', 'out');

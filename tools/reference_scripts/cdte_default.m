% CdTe default problem (CdTe/KROGER_CdTe_default_conditions.m), equilibrium and full quench,
% and the stoichiometry loop of examples/E14 at three compositions
[conditions, defects] = KROGER_CdTe_default_conditions([1173 1073], DATABASE('CdTe_Intuon_natives'));
a = KROGER.EQ(conditions, defects);
f = KROGER.FQ(a, conditions, defects);
out.EFn = a.EFn;
out.cs = a.cs;
out.mu = a.mu;
out.stoich = a.stoich;
out.element_totals = a.element_totals;
out.fullquench_EFn = f.EFn;
out.fullquench_cs = f.cs;
x = 0.5 + [-0.2e-4 0.5e-4 2e-4];
out.x_Te = x;
for k = 1:3
    c = KROGER_CdTe_set_stoichiometry(conditions, defects, x(k));
    s = KROGER.EQ(c, defects);
    out.(sprintf('loop_EFn_%d', k)) = s.EFn;
    out.(sprintf('loop_defects_%d', k)) = s.defects;
    out.(sprintf('loop_mu_%d', k)) = s.mu;
end
save('-v7', OUTFILE, '-struct', 'out');

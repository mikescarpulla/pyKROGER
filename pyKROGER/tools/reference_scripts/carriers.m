% reference carrier concentrations (core/carrier_concentrations.m, carrier_potential.m)
c.num_sites = 1.91e22*ones(9, 1);
c.sth_flag = 1;
c.E_relax_sth1 = 0.52;
c.E_relax_sth2 = 0.53;
EF = linspace(-0.5, 5.5, 25);
flags = {'Boltz', 'FD', 'Hybrid'};
out = struct();
out.EF = EF;
for k = 1:3
    c.Boltz_or_FD_flag = flags{k};
    [cc, cl, dc] = carrier_concentrations(EF, 0.1, 4.9, 0, 1e19, 5e20, c);
    out.(['c_' flags{k}]) = cc;
    out.(['dc_' flags{k}]) = dc;
    phi = zeros(size(EF));
    for j = 1:numel(EF)
        phi(j) = carrier_potential(EF(j), 0.1, 4.9, 0, 1e19, 5e20, c);
    end
    out.(['phi_' flags{k}]) = phi;
end
save('-v7', OUTFILE, '-struct', 'out');

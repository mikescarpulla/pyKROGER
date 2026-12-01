% reference values of the Fermi-Dirac integrals (core/n_Fermi_Dirac.m, eta_Fermi_Dirac.m)
eta = linspace(-40, 30, 701);
[F12, Fm12] = n_Fermi_Dirac(eta, 1);
r = logspace(-12, 3, 301);
eta_of_r = eta_Fermi_Dirac(r, 1);
save('-v7', OUTFILE, 'eta', 'F12', 'Fm12', 'r', 'eta_of_r');

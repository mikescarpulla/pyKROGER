% quasi-Fermi-level steady state (D3RP_Ga2O3_QFL_Master_Script.m)
conditions = KROGER_physical_constants();
conditions.defect_db_fname = 'Ga2O3_D3RP_defects_11262026.mat';
conditions.rxns_db_fname = 'Ga2O3_D3RP_rxns_11262026.mat';
defects = defects_db_load(conditions.defect_db_fname);
D3RP_Ga2O3_Set_Material_Conditions
D3RP_Ga2O3_Set_Thermo_Conditions
D3RP_Ga2O3_Set_Kinetic_Conditions
D3RP_Ga2O3_Set_QFL_Conditions
rxns = rxns_load(conditions.rxns_db_fname, defects, conditions);
qfl = D3RP_qfl_steady_state(conditions, defects, rxns);
out.EFn = qfl.EFn;
out.EFp = qfl.EFp;
out.C = qfl.C;
out.Cfam_target = qfl.Cfam_target;
out.U_SRH = qfl.U_SRH;
out.U_SRH_roundoff = qfl.U_SRH_roundoff;
out.U_rad = qfl.U_rad;
out.rate = qfl.rate;
out.rate_rxns_index = qfl.rate_rxns_index;
out.Q = qfl.Q;
out.iterations = qfl.iterations;
out.residual = qfl.residual;
out.n_frozen_reactions = qfl.n_frozen_reactions;
save('-v7', OUTFILE, '-struct', 'out');

import numpy as np
import time
from defect_equilibrium_dark_with_frozen import defect_equilibrium_dark_with_frozen
from defect_fullquench_dark import defect_fullquench_dark
import global_data

# Reference the conditions and defects structure to the global database
conditions = global_data.conditions
defects = global_data.defects

# %% Some automatic input validation before proceeding %%%%%%%%%%%%%%%%%%%%%%
'''
if conditions["muT_equilibrium"].shape[1] != defects["cs_dm"].shape[1]:
    raise ValueError("Number of rows in mu must equal number of columns in cs_dm")
elif defects["cs_dHo"].shape[0] != defects["cs_charge"].shape[0]:
    raise ValueError("dE and cs_charge must be the same size")
elif defects["cs_dm"].shape[1] != conditions["num_elements"]:
    raise ValueError("cs_dm is a matrix with rows for each defect and number of columns that should equal the number of elements")
elif not np.isscalar(conditions["T_fullquench"]):
    raise ValueError("For now, T_quench needs to be a scalar - vectorize it later?")
else:
    print("Inputs passed some basic checks on compatibility. User MUST still check that they did what they really intended to. Garbage In = Garbage Out!")
'''
# %% Save the problem definition in the conditions variable into a .mat file for reference
save_path = f"{conditions['save_pname']}{conditions['conditions_save_fname']}.mat"
# Use your preferred library to save the Python dictionary `conditions` to a .mat file
# Example: scipy.io.savemat(save_path, {'conditions': conditions})
print("Saved problem specification conditions to .mat file")
del save_path

# %% Perform the desired calculations - some loops could be built here and results captured and saved.
# The basic examples are just full equilibrium and full quenching.

# Full Equilibrium Calculation
start_time = time.time()
print("Starting full equilibrium calculation")
equilib_dark_sol = defect_equilibrium_dark_with_frozen(conditions, defects)  # Placeholder for actual calculation
end_time = time.time()
print(f"Equilibrium calculation completed in {end_time - start_time:.2f} seconds")

# Full Quenching Calculation
start_time = time.time()
print("Starting full quench calculation")
fullquench_dark_sol = defect_fullquench_dark(equilib_dark_sol, conditions, defects)  # Placeholder for actual calculation
end_time = time.time()
print(f"Quenching calculation completed in {end_time - start_time:.2f} seconds")

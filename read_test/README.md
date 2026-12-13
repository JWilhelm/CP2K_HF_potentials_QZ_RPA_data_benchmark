# Read test of the new and changed basis entries

Every new or changed entry of `data/BASIS_QZ_RPA` (146 entries) is read by CP2K 2026.1 for one free atom with its matching
`data/HF_POTENTIALS` entry (PBE, atomic guess, two SCF steps; `make_read_test_inputs.py` writes the inputs). Two more runs read
Xe and Rn GTH-HF-q26 with the standard QZ-RPA set, because these two potentials have no basis of their own.

Result: 148 of 148 runs finish with an energy and without an abort (`table_all_runs.csv`).

In the first pass, 2 of 148 runs aborted with "Cholesky decompose failed": Ga QZ-RPA-DEC-q3 and In QZ-RPA-DEC-q3. The entries had
more contracted functions than primitives in one shell, because removing unused tight primitives had kept every function of the
contraction. A check of the whole file found the same fault in Zn QZ-RPA-q2, Ge QZ-RPA-DEC-q4 and Pb QZ-RPA-q4. All five were
rebuilt with the fixed selection script and pass now.

# Benchmarks of the CP2K data files HF_POTENTIALS, HF_SOC_POTENTIALS, BASIS_QZ_RPA and BASIS_AUG_MOLOPT_GTH

Tests of the data files of the CP2K pull request [update: link]: all inputs, outputs, scripts and a table of all test cases for every number quoted there. Each folder has its own README with the details. Numbers marked [update] are provisional (state 13 Dec 2026, 06:50).

| Folder | Tests | Result |
|---|---|---|
| `HF_POTENTIALS` | 150 potentials GTH-HF-q<n> compared number by number with the file of J. Hutter (github.com/juerghutter/GTH, folder HF) and with the current CP2K master | 148 of 150 identical to J. Hutter's (not Ba q10, Al q11); 13 changed and 79 added against the current CP2K master |
| `HF_SOC_POTENTIALS` | spin-orbit coefficients of 146 potentials against all-electron X2C Hartree-Fock atoms and 98 diatomic molecules | spin-orbit splittings within 2 % for 552 of 637 levels; bond-length shift within 3 mÅ for 92 of 98 molecules |
| `BASIS_QZ_RPA` | 146 new or changed basis sets: condition number of the overlap matrix S(k) in real crystals | at most 1e8 for all QZ-RPA and QZ-RPA-q<n> sets, at most 1e10 for all QZ-RPA-DEC sets |
| `QZ_RPA_lattice_constants` | RPA lattice constants of 76 crystals against experiment | 67 of 76 [update] converged; mean absolute deviation 0.53 % [update] |
| `QZ_RPA_METAL` | RPA lattice constants of seven elemental metals with QZ-RPA-METAL | deviation −1.26 % to +0.20 % (with spin-orbit coupling −1.27 % to +0.20 %) |
| `BASIS_AUG_MOLOPT_GTH` | band energies of the refitted aug-MOLOPT-GTH basis sets against ABINIT, 2668 test cases | 2D materials: median error 32.0 → 18.8 meV |
| `read_test` | CP2K reads every new or changed basis set with its potential | 148 of 148 runs finish |

## HF_POTENTIALS

`table_all_entries.csv` lists all 150 potentials GTH-HF-q<n> of `data/HF_POTENTIALS` and the four all-electron entries of H, He, Li, Be: 148 of 150 potentials are identical to the published parameters of J. Hutter; the two others are Ba GTH-HF-q10 (J. Hutter's Ba q10 binds a spurious 4f state, the entry here does not) and Al GTH-HF-q11 (new, J. Hutter's file has only Al q3). Against the current CP2K master, 13 entries changed (Al q11, Ca q10, Cd q20, In q21, Sn q22, Sb q5, I q7, Cs q9, Ta q13, Hg q20, Bi q5, Po q6, At q7) and 79 are new.

`atom_eigenvalue_criterion.csv`: largest error of the Hartree-Fock atom divided by the limit of the UZH protocol, for the reference configuration (lower is better), for the 13 changed entries and Ba q10. The 12 entries that go back to J. Hutter's parameters were refits to atoms and molecules in the current CP2K master; five of them had a ratio of 14 to 38 there (Sb 22.4, I 16.3, Bi 14.5, Po 31.1, At 38.1) against 3.8 to 9.6 with J. Hutter's parameters. Ca is the one entry where the current CP2K master is better (5.0 against 13.5). J. Hutter's Ba q10 has a ratio of 14393 because of the spurious state; the entry kept here has 2.3.

`hf_bond_lengths_vs_all_electron.csv`: Hartree-Fock bond lengths of 101 diatomic molecules that contain one of the 13 elements, against all-electron Hartree-Fock. Going back to J. Hutter's parameters makes the bond lengths worse: for the 92 molecules of the 12 elements with a value for both files, the mean absolute error rises from 4.9 mÅ (current CP2K master) to 12.8 mÅ (this pull request); the error is larger in 77 and smaller in 15 of the 92 molecules, the largest is +50.3 mÅ (HgC). SnN has no minimum with J. Hutter's Sn q22. The potentials of this pull request reproduce the atom, which is what the UZH protocol fits.

`scripts/`: comparison with J. Hutter's file, atom check, check for spurious bound states, molecule runs.

## HF_SOC_POTENTIALS

Spin-orbit coefficients k_ij for the 146 GTH-HF potentials that have projectors with l > 0 (67 standard potentials and 79 further potentials GTH-HF-q<n>), fitted for each potential to all-electron two-component X2C Hartree-Fock atoms (neutral atom, cation, 0.1 electron in empty valence levels).

- Spin-orbit splittings of the levels (all-electron value at least 5 meV): 552 of 637 within 2 % in the configurations used in the fit, 452 of 584 within 2 % in configurations not used in the fit (dication, promoted atom, anion). Outside 5 % are mainly C, N, O, F (no p projector, so the splitting is zero), the potentials with one valence electron of Cs, Rb, Cu, Ag, Au, and weakly bound levels (`soc_splittings.csv`).
- Shifts of the level centres and changes of the spin-orbit energy between configurations within max(20 meV, 10 %) of all-electron: 59 of 67 standard potentials (not reached: Sn, Re, Os, Ir, Hg, Pb, Bi, At) and 52 of 79 further potentials. Not reached are shifts of deep semicore levels (Rn q26 5p: −1270 meV all-electron, −24 meV pseudopotential; Bi q23 5p; Os, Re, Ir, Hg 5p 10–15 % off), which the form of the potential with one radial projector for both j cannot reproduce together with the splittings; for the large-core potentials Ta q5 to Pb q4 the change of the spin-orbit energy to the dication is 23–45 meV off; Po q16 and At q17 fail in the promoted configuration (`soc_level_shifts.csv`, `soc_energy_changes.csv`).
- 98 diatomic molecules without unpaired electrons: 96 computed; the bond-length shift by spin-orbit coupling is within 3 mÅ of all-electron for 92 of them (with the coefficients of Hartwigsen, Goedecker and Hutter: 75). Largest deviations: BiP −8.6, PbPo +8.1, BiN +5.8 mÅ. Not computed: CdO (the all-electron X2C SCF does not converge) and HgO (no state without unpaired electrons once spin-orbit coupling is included) (`soc_molecules.csv`).

`figures/`, `scripts/` (PySCF 2.15.1), `soc_results.tar.gz` (all raw results and logs).

## BASIS_QZ_RPA

`table_all_entries.csv`: the 146 basis sets that are new (132) or changed (14) against the current CP2K master, with contraction, largest log10 of the condition number of S(k) over the real crystals that contain the element, the crystal where it occurs, the loss of RPA correlation energy by the contraction, and the number of removed primitives without weight. 77 QZ-RPA-q<n> and 13 QZ-RPA sets: at most 10^8.00 (90 of 90). 51 QZ-RPA-DEC sets (less contracted): at most 10^9.95 (51 of 51 below 1e10). Five QZ-RPA-METAL sets (K, Ca, Sr, Cs, Ba) are made for elemental metals only; K and Ba have no value in the table, Ca reaches 10^9.28 in CaO. At and Rn have no crystals; their sets are tested on the cells of the ACWF verification set.

## QZ_RPA_lattice_constants

RPA lattice constants (CP2K RI-RS RPA cell optimisation) with the potentials and basis sets of this pull request. Test set, fixed before the runs: 76 crystals (list in `lattice_constants.csv` and `open_crystals.txt`). Only runs whose potential and basis entries are identical in every number to the data files are counted (`scan_summary.txt`).

- Converged: 67 of 76 [update]. Not reached: InSe, KTaO₃, brucite Mg(OH)₂, diamond, ScF₃ (running), MoO₃ (not converged), PdO, YN (not run), ScN (no band gap in the PBE reference) [update].
- Mean absolute deviation from the experiment without zero-point vibration and thermal expansion: 0.53 % [update] over 87 [update] lattice parameters of 65 [update] crystals, without spin-orbit coupling (quartz and CO₂ have no corrected experiment and are not in the mean).
- With spin-orbit coupling: 19 [update] crystals so far, 0.75 % with against 0.73 % without spin-orbit coupling over their 23 lattice parameters [update]; these runs still use the spin-orbit coefficients before the final fit and are rerun.
- Rows for further potentials (Pb GTH-HF-q14 with QZ-RPA-q14 or QZ-RPA-DEC-q14, Pb QZ-RPA-DEC) are marked in the column `variant` [update].

`runs/<run>/`: input, final restart file and end of the output of every run; `scripts/` rebuild the table.

## QZ_RPA_METAL

RPA lattice constants of seven elemental metals (Na, K, Rb, Cs, Ba bcc; Ca, Sr fcc) with the QZ-RPA-METAL basis sets, from Birch-Murnaghan fits of seven lattice constants each, against the low-temperature experiment without zero-point vibration and thermal expansion (`rpa_lattice_constants_qz_rpa_metal.csv`): Na −1.14 %, K −1.24 %, Rb −1.26 %, Cs −0.54 %, Ca +0.20 %, Sr −0.20 %, Ba −0.32 %. With spin-orbit coupling (final coefficients, shift of a0 from PBE with ABINIT, folder `spin_orbit_shift_abinit/`): Na −1.14 %, K −1.24 %, Rb −1.27 %, Cs −0.58 %, Ca +0.20 %, Sr −0.21 %, Ba −0.37 % (mean absolute deviation 0.72 % against 0.70 % without); Mg QZ-RPA-METAL has no RPA lattice constant yet (hcp).

## BASIS_AUG_MOLOPT_GTH

Band energies against ABINIT for the aug-SZV-MOLOPT-GTH, aug-DZVP-MOLOPT-GTH and aug-TZVP-MOLOPT-GTH basis sets (tier 1 and tier 2) of Fe, Co, Ni, Ru, Rh, Pd, Re, Ir, Os: 34 entries refitted, 5 Os entries added, 7 unchanged. `table_all_test_cases.csv` has all 2668 test cases, with the entries of the current CP2K master for comparison. Test sets, fixed before the runs: the four C2DB layer materials of each metal (36 materials), and the ten ACWF verification cells of each metal plus every experimental crystal that contains it (122 cells).

- C2DB layers: error lower by more than 1 meV in 118 and higher in 6 of 136 test cases (median 32.0 → 18.8 meV).
- Bulk cells, valence bands: lower in 169, higher in 47 of 340 (median 6.9 → 5.3 meV); conduction bands up to 5 eV: lower in 161, higher in 78 of 340 (8.6 → 6.3 meV).
- Experimental crystals, valence bands: lower in 68, higher in 29 of 128 (9.4 → 7.2 meV).

## read_test

Every new or changed entry of `data/BASIS_QZ_RPA` (146) is read by CP2K for one free atom with its potential of `data/HF_POTENTIALS`; two more runs read Xe and Rn GTH-HF-q26, which have no basis set of their own, with the standard QZ-RPA set. 148 of 148 runs finish with an energy (`table_all_runs.csv`). In the first pass 2 of 148 runs stopped with "Cholesky decompose failed" (Ga and In QZ-RPA-DEC-q3: more contracted functions than primitives); the same fault was found in Zn QZ-RPA-q2, Ge QZ-RPA-DEC-q4 and Pb QZ-RPA-q4, and all five entries were rebuilt.

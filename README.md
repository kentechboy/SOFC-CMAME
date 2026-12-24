# Concentration and flux error bounds for reactive transport with unequal dispersion and their application to direct-ammonia solid oxide fuel cells

**Authors:** Dongyun Kim, Kiho Bae, and Hyunju Kim (corresponding author).

**Manuscript status:** Submitted to *Computer Methods in Applied Mechanics and Engineering* on 24 December 2026. This is the reproducibility repository for the submitted manuscript; no publication DOI has been assigned.

This repository contains the experimental subset, numerical results and programs used to check the paper's comparisons and reproduce Figures 1–8. The application is a direct-ammonia solid oxide fuel cell. The main checks use the archived coefficients. A separate procedure estimates them again from the training sweeps.

## Run the numerical checks

Use a fresh working copy. Some programs write result tables back into that copy. Run from its top level with Python 3.12, an isolated environment, no external project on PYTHONPATH and Python assertions enabled. The pinned packages were used with Python 3.12.5.

    python -m pip install -r requirements.txt
    python -B codes/replay.py
    python -B codes/figures_short.py
    python -B codes/figure6/intervals.py

The two largest CSV tables use lossless gzip compression. Leave both .csv.gz files in place. All scripts below read them directly.

The first script interpolates the first crossing of each of 101 current densities in each of the 12 sweeps. It then checks the feed comparisons, operating history calculations and selected finite-volume results. It uses the stored voltage enclosures for 627,160 current–feed rectangles and 864,000 boxes with varying dispersion. The two median interval widths should be 21.484375 and 0.9375 sccm. The finite-volume checks cover the subdivision into 3,728 boxes, five individual error calculations and four single corrections.

The second script writes six PDFs in output/. The third builds the data and interval labels for Figure 6. It checks the 144 initial dispersion boxes and the stored refinement decisions, including 1,078 final subboxes. It does not repeat the upstream transport solves.

## Recreate the figures

| Figure | Input and method | Output |
|---|---|---|
| 1 | Manufactured solution in depletion.py | output/01_front.pdf |
| 2 | Rate exponents from Proposition 5, drawn in TikZ | codes/reference.pdf |
| 3 | comparison.csv and refine.csv | output/03_mesh.pdf |
| 4 | companion.csv, filtered_flux.csv and hydrogen_gap.csv | output/04_species.pdf |
| 5 | joint_bands.csv | output/05_current.pdf |
| 6 | joint_cover.csv.gz, box_cover.csv.gz, box_refined.csv and box_summary.csv | codes/figure6/operating.pdf |
| 7 | history_gains.csv and plateau_gains.csv | output/07_gains.pdf |
| 8 | history_gains.csv and history_margin.csv | output/08_history.pdf |

For Figures 2 and 6 use a TeX installation with pdfLaTeX, standalone, TikZ, Latin Modern and Helvetica. Figure 6 also needs the Blender 3.4.1 executable with its bundled Python and Cycles. After the commands above, run the following from the top level in a shell with both executables on PATH.

    (cd codes && pdflatex -halt-on-error reference.tex)
    cd codes/figure6
    blender -b -t 6 --factory-startup --python-exit-code 1 -P scene.py -- 2200
    blender -b Operating_margin.blend --disable-autoexec --python-exit-code 1 -P blendcheck.py
    pdflatex -halt-on-error operating.tex

Panel 6a shows the lower voltage margin for equal dispersion coefficients. Each of the 4,520 blocks spans a feed interval and a current strip. The two margin limits determine its colour. Panel 6b uses the full dispersion range. Its lower limits follow from exclusions at one admissible dispersion setting. Its upper limits come from the refined tests at 60 and 70 sccm. The countertransport prediction at 60 sccm changes with the voltage law. There was no experimental sweep at this feed.

## Data and scope

- **data/experimental/** contains the 12 cell 5 evaluation sweeps on ammonia in acquisition order at 700 and 800 °C. Each temperature has data at 10, 20, 50, 100 and 200 sccm and a second run at 100. The v2 file identifies the main 100 sccm run. The files contain voltage in V, current in A, current density in A/cm² and power density in W/cm². In history.csv, start is elapsed time in seconds from the earliest included run. The impedance and low-frequency data cover the selected high-feed comparison.
- **data/experimental/calibration/** contains 24 hydrogen sweeps and five ammonia sweeps for cell 5, plus training.csv. Its columns identify the file, fuel, furnace temperature in °C, feed in sccm and role. The ammonia evaluation sweeps at 700 and 800 °C are excluded from this step.
- **data/numerical/** contains the selected decimal coefficients in finite_profiles.csv, first crossings in transfer_sweeps.csv, computed profiles, voltage enclosures, interval comparisons and finite-volume checks. The label original denotes the hydrogen-loss law. The other law is countertransport. The gain tables use mV. To obtain mV from the integer margins in history_margin.csv and the generated margins.csv, divide by 100,000,000.
- Table 1 uses the comparison and refinement runs. Timings depend on hardware. Table 2 uses the two coefficient vectors. Table 3 uses box_summary.csv. Other cells, instrument archives and absolute start times are outside this subset.

## Estimate the voltage coefficients again

From the top level, run

    python -B codes/finite_rates.py

The program reads the 29 training sweeps. It selects 13 equispaced indices among samples with current density above zero and voltage of at least 0.2 V. It estimates the hydrogen parameters, then the complete-decomposition parameters, and scans log activity from −4 to 4 in steps of 0.5. The files output/activity_scan.csv and output/refitted_profiles.csv keep the scan and selected coefficients separate from the published calculation.

Both laws selected log activity 2.5 in the reference calculation and a local rerun. Nine candidates per law, from −4 to 0, failed the model or solver checks and were excluded. The scan includes the failure reasons. The refitted values can differ slightly. For the hydrogen-loss law the cooling coefficient was 1.19139 K in the rerun and 1.19112 K in the archive. The change in the best root mean square error was below 0.00007 mV for both laws. Use the archived decimals for the interval tests. Replacing coefficients would require recalculating the corresponding enclosures.

## Longer calculations

For the graded-grid study, start in the top level of a separate fresh copy. The scripts use multiprocessing and can take substantially longer than replay.py.

    python -B codes/fv_certificate.py
    python -B codes/fv_one_step.py
    python -B codes/fv_grid_check.py
    python -B codes/recheck_160.py

The integer mesh coordinates in fv_knots.npy are scaled by 2⁴⁰. Divide by that factor to recover the nodes. The final command rechecks the box calculations at higher precision. The flux guarantee is conditional on the mesh, model and discrete balance assumptions in the paper. The other Python modules supply functions used by these programs. Some historical standalone routines require data outside this subset.

## Access and reuse

This repository contains the [experimental and numerical data](data/) and [code](codes/) for the study. No separate reuse licence is included.

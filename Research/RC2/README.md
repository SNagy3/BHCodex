# RC2 reproducibility
Install the package and run the complete existing test suite with the ui extra. The independent solver imports numpy, scipy, sympy and pandas but no BHCodex solver:
    python Research/RC2/cleanroom.py --history historical --output rc2_independent
Extract the original alpha2 and alpha4 artifacts from the listed RC2 workflow into historical/alpha2 and historical/alpha4 (the historical source run IDs are embedded in the workflow). Verify each SHA-256 manifest before using it. The independent output is compared to the original archived alpha2 static and alpha4 rotating datasets. The fresh pipeline output is compared to historical CSVs in fresh_comparison.csv. See docs/RC2_REVIEW_STATUS.md for exact artifact IDs, scope and limits.
The original RC1 PDFs and audit sources are in Research/RC1. The new addendum is Paper/RC2/Review_Addendum.tex.

# Publishing this repository with a Zenodo DOI

1. Sign in to https://zenodo.org with your GitHub account (subrahmanyamtanala-rgb), open *Account → GitHub*, and switch on the repository `soc-fusion-benchmark` (create it on GitHub first, public, empty).
2. Unzip the package, then from its top folder:
   ```
   git init && git add . && git commit -m "v1.0.0: code and derived tables for the JEST submission"
   git branch -M main
   git remote add origin https://github.com/subrahmanyamtanala-rgb/soc-fusion-benchmark.git
   git push -u origin main
   ```
3. On GitHub, create a release with tag `v1.0.0`. Zenodo archives it within a few minutes and shows the DOI (`10.5281/zenodo.<number>`).
4. Replace every `10.5281/zenodo.XXXXXXX` with that DOI:
   - `manuscript/main.tex` (Data availability, twice in one line)
   - `README.md`, `CITATION.cff`
   Then recompile the manuscript (`pdflatex main && bibtex main && pdflatex main && pdflatex main`).
5. Optionally push the DOI change and tag `v1.0.1`; cite the concept DOI (Zenodo shows both) if you want the citation to always resolve to the latest version.

The battery data are not in the repository (Mendeley Data licence and size); `.gitignore` excludes caches and pickles.

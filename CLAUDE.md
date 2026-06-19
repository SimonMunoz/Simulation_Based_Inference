# Simulation-Based Inference

## Project Overview
Tutorial and lecture materials on Simulation-Based Inference (SBI) for computational neuroscience. Includes two neural mass model examples:
- **Jansen-Rit model** — classical 3-population cortical column for EEG
- **Larter-Breakspear 4D model (PV/SST)** — 4-state model with parvalbumin and somatostatin inhibitory interneurons (from LarterBreakspearPVSST_Inhib_Fixed.py)

## Files
- `sbi_tutorial_computational_neuroscience.py` — Python tutorial with simulators, grid search, and SBI (SNPE) for both models
- `lecture_sbi.tex` — PhD-level lecture notes (LaTeX article, not beamer)
- `lecture_sbi.pdf` — Compiled lecture notes

## Dependencies
```
pip install sbi torch numpy scipy matplotlib
```

## Key Conventions
- Log-PSD on log-spaced frequency grid as summary statistics
- MSE loss with optimal gain offset (frees one amplitude DOF)
- Amplitude/kurtosis screening for regime selection (AMP_MIN=0.02, KURT_MIN=3.0)
- Parameter bounds from PARAM_REGISTRY in the tvbo-optim pipeline
- Transient discard: first 2000 ms

## LaTeX Compilation
```
pdflatex lecture_sbi.tex && pdflatex lecture_sbi.tex
```

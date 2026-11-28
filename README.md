# Natural Induction in Gene Regulatory Networks

**Main research codebase for the MSc dissertation**  
[Repository](https://github.com/Josh999999/MSc-Final-Project)

This repository contains the main model, experiment implementations, analysis and plotting utilities, regression tests, and IRIDIS job scripts for the dissertation *Natural Induction in Gene Regulatory Networks: Conditions for Transfer from Self-Modelling Networks*.

The implementation investigates a two-layer, within-lifetime induction process in a gene regulatory network (GRN): a plastic search over phenotype under fitness and energy gates, followed by a contrastive update to the interaction matrix over an outer sequence of induction rounds. The dissertation evaluates whether this process improves within-lifetime adaptation and whether adaptive ability can guide evolutionary change.

> **Scope note:** this README describes the code organisation and experimental design documented in the dissertation and visible repository tree. Check the scripts and `Config.py` in the checked-out revision before relying on any command-line options or parameter values.

## Repository contents

The main code is organised around a shared model implementation. Experiments import the same development, plastic-search, and induction routines rather than maintaining separate copies of the model.

| File | Responsibility |
|---|---|
| `Config.py` | Central configuration dataclass and default model parameters |
| `Data.py` | Data and result handling |
| `GRN.py` | Gene regulatory network and development |
| `Interactions.py` | Construction of interaction matrices |
| `Mutations.py` | Genetic and interaction-matrix mutation operations |
| `Plastic_Induction.py` | Within-lifetime plastic search |
| `R_round_induction.py` | Repeated/outer induction-round logic |
| `Induction.py` | Shared induction entry point |
| `Tenets.py` | Measurement of tenets and synthesis of prescribed `(G, B)` configurations |
| `Evolution.py` | Evolutionary loop |
| `Evolution_Experiment.py` | Shared evolutionary comparison harness |
| `Analysis.py` | Analysis of recorded experiment data |
| `Plotting.py` | Plot generation from recorded arrays |
| `Experiment1.py`–`Experiment8.py` | Experiment entry points |
| `tests.py` | Regression suite |
| `job_experiment*.sh` | IRIDIS/SLURM job scripts |
| `run_local.sh`, `setup_env.sh`, `_setup.sh` | Local setup and execution helpers |
| `submit_all.sh` | Batch submission helper |

The repository also contains experiment-specific folders (`Experiment1`–`Experiment8`) and an `out` directory for generated output.

## Model overview

The model separates genotype, phenotype, and regulatory interactions:

- **Genotype (`G`)** supplies the initial state for development.
- **Interaction matrix (`B`)** determines how the state variables influence one another.
- **Development** transforms the initial state into a developed phenotype.
- **Plastic induction** searches over phenotype during a lifetime, subject to the model's fitness and energy gates.
- **Contrastive induction** updates the interaction matrix across induction rounds.
- **Evolution** changes heritable model components under selection and mutation.

```mermaid
flowchart TD
    G[Genotype G] --> D[GRN development]
    B[Interaction matrix B] --> D
    D --> P[Developed phenotype P]
    P --> S[Plastic search under fitness and energy gates]
    S --> U[Contrastive update to B]
    U --> B
    G --> E[Evolutionary mutation and selection]
    B --> E
    E --> G
```

`Induction.py` provides the common entry point for the induction processes. Both processes return a shared result structure, so the evolutionary loop does not need to branch on which induction implementation is active.

## Experiments

The dissertation groups the experiment scripts as follows:

| Scripts | Purpose |
|---|---|
| `Experiment1.py`–`Experiment5.py` | Static studies across the two-tenet space and interaction-matrix builders |
| `Experiment6.py`–`Experiment7.py` | Evolutionary comparisons run through `Evolution_Experiment.py` |
| `Experiment8.py` | Design-grid experiment, run as one cluster task per configuration and seed |

The dissertation's design uses one shared `Config` object to hold model parameters. Experiment code creates a configuration, applies the relevant overrides, and passes it into the model. This makes the settings used by an individual run recoverable from its configuration and helps ensure comparison arms differ only in the intended variable.

### Regression tests

`tests.py` contains regression checks for behaviours that were important to preserve during development. The dissertation describes the test suite as being run at the beginning of cluster jobs. Run it from the repository root using the command below if the checked-out revision exposes it as a standard Python test script:

```bash
python tests.py
```

## Requirements

The repository's `requirements.txt` currently lists:

- `numpy`
- `matplotlib`

A Python installation compatible with those packages is required. The dissertation also documents IRIDIS job scripts for cluster execution.

## Setup

Clone the repository and enter its root directory:

```bash
git clone https://github.com/Josh999999/MSc-Final-Project.git
cd MSc-Final-Project
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the listed dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running experiments

The repository contains individual experiment scripts, local helper scripts, and cluster submission scripts. The precise invocation and required arguments should be taken from the script itself and the matching shell/job file in the revision being used.

For example, inspect an experiment before running it:

```bash
python Experiment1.py
```

Use the corresponding `job_experiment*.sh` scripts for the documented IRIDIS/SLURM workflow. Review paths, resource requests, environment activation, and output destinations in those scripts before submitting jobs on a different cluster.

## Reproducibility

For a reproducible run:

1. Record the Git commit or release being used.
2. Preserve the complete `Config` values for the run.
3. Record the experiment number, random seed, and any experiment-specific overrides.
4. Keep the output files associated with that configuration.
5. For evolutionary comparisons, use the shared experiment harness so that the comparison arms retain the same settings except for the intended induction difference.

The `out` and experiment result folders contain generated outputs in the repository revision. Plotting utilities operate on recorded arrays rather than implementing model logic.

## Dissertation relationship

This is the principal codebase for Chapter 3 and Chapter 5, with supporting regression tests (Appendix B) and IRIDIS job scripts. The dissertation's Appendix C identifies this repository as the location of the main model and experiments.

## Related repositories

The dissertation's three standalone reproductions are maintained separately:

- [Hinton & Nowlan reproduction](https://github.com/Josh999999/How-learning-can-guide-evolution)
- [Self-modelling Hopfield network](https://github.com/Josh999999/Self-Modelling-Hopefield-Network)
- [Evolving GRNs and Hebbian interactions](https://github.com/Josh999999/Heb-s-Rule-GRN)

## Citation

If you use this code in academic work, cite the dissertation and the relevant underlying papers. Add the final dissertation bibliographic details here once the submitted version's author/title metadata has been finalised.

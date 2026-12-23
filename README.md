# Vehicle Digital Twin

This project analyses saved CAN bus recordings for five classes of traffic (Normal, DoS, Fuzzy, Gear and RPM). A digital twin learns normal timing and payload patterns from training messages. Each 100-message window advances by 50 messages. A classifier labels the window and a Gaussian mixture model flags unusual windows classified as normal for review. An anomaly alone does not establish an attack.

## Start with synthetic data

Run these commands from the repository root in PowerShell with Python 3.10 or newer. The pipeline tests use generated inputs and need no downloaded recordings.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_pipeline.py -q
```

The included 1,500-row CSV can be recreated with `python examples/generate_sample.py`. It exercises the input format. Training requires the recordings below.

## Build the dashboard locally

The raw HCRL Car-Hacking recordings are **not included** in this directory. Obtain them from the [HCRL dataset page](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset), respecting its terms, then place these files in `data/`:

```text
DoS_dataset.csv
Fuzzy_dataset.csv
gear_dataset.csv
RPM_dataset.csv
normal_run_data.txt
```

With the environment active, run the following commands. The builder adds a windows_ prefix to the twin arrays file. The copy gives the demo loader its expected filename.

```powershell
python src/parse_data.py data parsed
python src/build_dataset.py parsed demo_data/windows.npz
Copy-Item demo_data/windows_twin_arrays.npz demo_data/twin_arrays.npz
python src/prepare_demo.py
python src/inference.py examples/synthetic_can.csv
python -m pytest -q
python -m streamlit run src/app.py
```

Open the local URL printed by Streamlit. Select **Analyse a log** to try the sample. The command-line analysis writes predictions and reports to `results/analysis/`. On Windows, subsequent launches can use `Start_Review_Demo.bat`. Runtime and dashboard tests depend on locally built artifacts. Some checks may vary with the dataset and model versions.

## Full model comparison

Run the longer experiment separately to preserve demo outputs. It selects settings on validation data and evaluates held-out windows. Inspect the generated metrics before drawing conclusions.

```powershell
python src/run_experiments.py demo_data/windows.npz parsed results/full_run
python src/make_figures.py results/full_run figures/full_run
python -m streamlit run src/app.py -- results/full_run windows_twin.pkl
```

## Data and privacy

Keep recordings and reports local. This source release excludes raw and derived datasets, serialized models, private review documents, generated figures and results, environments and caches. Load only trusted, locally generated pickle and joblib files. Leave VDT_LLM unset for offline reports. Setting it to ollama enables an optional local service request.

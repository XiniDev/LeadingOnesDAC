# LeadingOnes — DDQN & Dyna-DDQN

This repository contains example scripts to train **DDQN** and **Dyna-DDQN** agents on the LeadingOnes benchmark, plus utilities to **plot** results.
The LeadingOnes folder is partially from a custom private fork of https://github.com/ndangtt/LeadingOnesDAC provided by supervisor, which is why the entire folder is included in the submission.

---

## 1) Installation (Linux + Miniconda)

1. Clone Nguyen Dang's DACBench's fork at: https://github.com/ndangtt/DACBench/
   Then run the script `./compile.sh` inside `/DACBench/dacbench/envs/policies/theory/calculate_optimal_policy/compile.sh`:
   ```bash
   cd /DACBench/dacbench/envs/policies/theory/calculate_optimal_policy
   bash ./compile.sh
   ```
   (comment out the last line of the `./compile.sh` if not using MAC before running)

2. Go back to the root folder and take the `setup.cfg` at the root folder and replace the `setup.cfg` in the `DACBench` directory
   (the one in there has some compatability issues for some reason)

3. Run the Miniconda installer (download the latest linux version https://www.anaconda.com/docs/getting-started/miniconda/main):
   ```bash
   bash ./Miniconda3-latest-Linux-x86_64.sh
   ```

4. Initialize conda (restart your shell afterward):
   ```bash
   conda init
   ```
   If `conda` isn’t on `PATH`, run:
   ```bash
   /path/to/conda init
   ```

5. Set up the project:
   ```bash
   bash start.sh
   ```

6. Activate the environment:
   ```bash
   conda activate dacbench
   ```

---

## 2) Project layout

Some other unrelated / extra information documents omitted:
```
LeadingOnes/
    examples/
        ddqn/
            run.sh
            train_conf.yml
        dyna_ddqn/
            run.sh
            train_conf.yml
        analyse_results_rep.py
        plot.py
    experiments/
    scripts/
        ddqn_local/
            ddqn.py
            dyna_ddqn.py
        run_experiment_rep.py
```

---

## 3) Training

Go to the examples folder:
```bash
cd LeadingOnes/examples
```

### DDQN
```bash
cd ddqn
sh ./run.sh
```

### Dyna-DDQN
```bash
cd dyna_ddqn
sh ./run.sh
```

- Edit **`train_conf.yml`** to change agent settings.
- The number of repeats is set in **`run.sh`** (default `-r 5`).
- <span style="background-color: #FF0000">**Important:** If you run multiple configurations to compare, **rename or move** the previous output folder **before** starting the next run to avoid overwriting.</span>

---

## 4) Example output structure (for grouped plots)

See `dyna_ddqn/ramp06_example` for a template (folders are empty as it only serves as a template please run your own experiments for testing):

```
ramp06_example/
 ├─ 5003/
 │   ├─ seed1/
 │   ├─ seed2/
 │   ├─ seed3/
 │   ├─ ...
 │   └─ results (aggregated.pkl, experiment_summary.txt, ...)
 ├─ 5004/
 ├─ 5005/
 └─ ...
```

Each top-level folder (e.g., `5003`) is one run/config (often encoding `(n,k)` in the name).

---

## 5) Plotting

From `LeadingOnes/examples`:

### Quick example
```bash
python plot.py -r dyna_ddqn/ramp06_example -n -l -o all
```

### General usage
```bash
python plot.py \
  -r <root-folder> \
  [-l] \
  [-x <x-axis-name> | -n] \
  [-i <inf-threshold>] \
  [-m <y-max>] \
  [-f <profile-subfolder>] \
  (-o <metric> | -o all | -t)
```

#### Required
- `-r <root-folder>` : folder containing the grouped runs.

#### Choose one plot mode
- `-o <metric>` : plot a metric. One of `auc`, `bpt`, `gap`, `hr`, `hr50`, `hr80`.
- `-o all` : render **all** metrics.
- `-t` : plot **Average time per run** from `experiment_summary.txt`.

#### Common flags
- `-l` : connect points with lines.
- `-x <name>` : custom x-axis label for **per-folder** plots (ignored if `-n` is used).
- `-n` : group by **n** (each `n` is a legend line), x-axis is **k**.
- `-f <profile>` : read metrics from `<run>/<profile>/aggregated.pkl` (instead of `<run>/aggregated.pkl`).
- `-i <inf-threshold>` : treat **any value ≥ threshold** as **∞** (drawn at the top line).
- `-m <y-max>` : **cap** the y-axis at `<y-max>`; values ≥ **( `-i` if set, else `<y-max>` )** are pinned to the top line.
  - If both `-i` and `-m` are provided: **`-i` sets what counts as ∞**, **`-m` sets the axis cap**.
- You may combine `-l`, `-n`, `-x`, `-i`, `-m` with **either** `-o ...` or `-t`.

#### Examples
- Plot all metrics by `n`, with lines:
  ```bash
  python plot.py -r dyna_ddqn/ramp06_example -n -l -o all
  ```
- Plot `AUC`, cap y at **0.5** and mark anything ≥ **0.5** at ∞ with lines and label the x as "group_type":
  ```bash
  python plot.py -r dyna_ddqn/group -l -o auc -x group_type -m 0.5
  ```
- Cap y at **0.5** but mark ∞ starting at **0.2**, and plot `GAP`:
  ```bash
  python plot.py -r dyna_ddqn/group -l -o gap -x group_type -i 0.2 -m 0.5
  ```
- Time plot by folder, with lines and a y-cap:
  ```bash
  python plot.py -r dyna_ddqn/group -t -l -m 2.0
  ```

---

## 6) Tips & troubleshooting

- **`conda: command not found`**  
  Use the absolute path to initialize: `/path/to/conda init`, restart the shell, then `conda activate dacbench`.

- **Training suddenly stops?**  
  Make sure ulimit -t is set to unlimited before running

- **Plots don’t show up**  
  The script **saves PNGs** next to your `-r` root (e.g., `auc_by_n.png`, `time_per_run.png`). If you’re on a headless server, copy these PNGs locally.

- **Outputs get overwritten**  
  Rename or move a previous output folder before launching a new run.

---

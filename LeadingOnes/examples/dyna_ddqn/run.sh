#!/usr/bin/env bash
set -e

# train agent
python ../../scripts/run_experiment_rep.py -s train_conf.yml -o output/ -r 5

# extract training results, plot training progress and the best policy
python ../analyse_results_rep.py output/
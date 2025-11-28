# train a DDQN agent
python ../scripts/run_experiment.py -s train_conf.yml -o example-02-output/

# extract training results, plot training progress and the best policy
python analyse_results.py example-02-output/

# open the plots
open example-02-output/eval/*.png
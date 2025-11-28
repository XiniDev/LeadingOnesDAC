format="pdf"
cp default/n50-k3-evenly_spread-run1/eval/progress-size_50_initObj_random.${format} plots/example-progress-plot-fluctuation-in-learning.${format}
cp default/n50-k10-evenly_spread-run1/eval/progress-size_50_initObj_random.${format} plots/example-progress-plot-learning-not-converge.${format}

cp gamma-and-loss/n100-k3-evenly_spread-gamma0.1-smooth_l1_loss-run2/eval/progress-size_100_initObj_random.png plots/example-smooth-learning-gamma0.1.${format}
cp gamma-and-loss/n100-k3-evenly_spread-gamma0.99-smooth_l1_loss-run2/eval/progress-size_100_initObj_random.png plots/example-smooth-learning-gamma0.99.${format}

cp gamma-and-loss/n100-k3-evenly_spread-gamma0-mse_loss-run0/eval/progress-size_100_initObj_random.png plots/example-progress-plot-reward-imp_minus_eval.${format}
cp gamma-and-loss-minus_eval/n100-k3-evenly_spread-gamma0-mse_loss-run0/eval/progress-size_100_initObj_random.png plots/example-progress-plot-reward-minus_eval.${format}
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n dacbench python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate dacbench
cd DACBench
pip install -e .[all,dev,example,docs]
cd ..
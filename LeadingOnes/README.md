# LeadingOnesDACNew

#### Installation:

- Clone and install my DACBench's fork at: https://github.com/ndangtt/DACBench/

- Set environment path in `~/.bashrc`:
  ```
  export PYTHONPATH=<DACBench_path>:$PYTHONPATH
  ```

#### Examples:

There are two examples in `examples/` folder:

- Example 1: a simple example on how to train a DDQN and evaluate it. The evaluation is calculated using formula, which can help to reduce computational cost significantly. To run this example:
  ```
  cd examples/
  python example_01.py
  ```

- Example 2: a more elaborate example, where we train a DDQN given a configuration `.yml` file, extract various summary statistics and make plots. To run this example:
  ```
  cd examples/
  chmod +x example_02.sh
  ./example_02.sh
  ```

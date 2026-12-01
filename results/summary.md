# Run results

Training samples: 343; test samples: 149; seed: 42.

Cost: 10 basis points per trade side. All strategies use the same evaluation period.

## Trading results

| Strategy | Net return | Gross return | Max drawdown | Exposure | Trade sides |
| --- | ---: | ---: | ---: | ---: | ---: |
| buy_hold | 38.8% | 39.1% | 10.1% | 100.0% | 2 |
| raw_mlp | 0.8% | 2.3% | 5.1% | 7.4% | 14 |
| raw_mlp_guard | 1.9% | 2.5% | 2.8% | 2.0% | 6 |
| quantum_mlp | 8.6% | 10.3% | 2.3% | 15.4% | 16 |
| quantum_mlp_guard | 2.8% | 3.4% | 1.3% | 3.4% | 6 |

## Direction prediction

| Model | Condition | Samples | Accuracy | Balanced accuracy |
| --- | --- | ---: | ---: | ---: |
| training_majority | all | 149 | 45.0% | 50.0% |
| always_up | all | 149 | 55.0% | 50.0% |
| raw_mlp | all | 149 | 47.0% | 51.3% |
| no_cnot_mlp | all | 149 | 45.0% | 50.0% |
| quantum_mlp | all | 149 | 49.7% | 53.2% |
| training_majority | quiet | 111 | 46.8% | 50.0% |
| always_up | quiet | 111 | 53.2% | 50.0% |
| raw_mlp | quiet | 111 | 47.7% | 50.7% |
| no_cnot_mlp | quiet | 111 | 46.8% | 50.0% |
| quantum_mlp | quiet | 111 | 49.5% | 52.4% |
| training_majority | volatile | 38 | 39.5% | 50.0% |
| always_up | volatile | 38 | 60.5% | 50.0% |
| raw_mlp | volatile | 38 | 44.7% | 50.9% |
| no_cnot_mlp | volatile | 38 | 39.5% | 50.0% |
| quantum_mlp | volatile | 38 | 50.0% | 50.6% |

Max drawdown is reported as a positive loss magnitude; smaller is better.
Exposure is the fraction of evaluated intervals holding stock.
Trade sides include entries, exits, and final liquidation.

This is one historical split of one stock. A higher return in this run does not establish a reliable trading edge or quantum advantage.

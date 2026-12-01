# Quantum Computing and Deep Learning for Quantitative Trading

A project for the **Qiskit Fall Fest PNC 2026 Hackathon**.

This experiment explores how quantum-transformed features affect a small neural network, then tests a simple stock-or-cash trading rule.

## Approach

- **Inputs:** daily return, five-day average return, and ten-day volatility.
- **Quantum computing:** a fixed three-qubit circuit with input-dependent RY rotations, CNOT gates `0 → 1 → 2`, and fixed RY(pi/4) readout rotations. Three Z expectation values become the new features.
- **Deep learning:** a `3 → 8 → 4 → 1` MLP; only the classical network is trained.
- **Trading guard:** hold stock when the prediction score is at least 0.5 and recent volatility is at or below the training-period median; otherwise hold cash.

Compare raw features, quantum features without CNOT, and the full quantum feature map. Quantum circuits are simulated locally with Qiskit.

A signal generated after today's close is executed at the next session's close. Its target is the return from that close to the following session's close.

## Run

Use Python 3.12. Historical AAPL adjusted prices are included in `data/aapl.csv`.

```bash
python -m pip install -r requirements.txt
python main.py --self-test
python main.py
```

## Results

Default run: seed 42, chronological training/test split, 343 training samples and 149 test intervals. Evaluation: **2016-07-15 to 2017-02-16**. Transaction cost: **0.1% per trade side**, including final liquidation.

| Strategy | Net return | Max drawdown | Stock exposure |
| --- | ---: | ---: | ---: |
| Buy and hold | 38.8% | 10.1% | 100.0% |
| Raw MLP | 0.8% | 5.1% | 7.4% |
| Raw MLP + guard | 1.9% | 2.8% | 2.0% |
| Quantum MLP | 8.6% | 2.3% | 15.4% |
| Quantum MLP + guard | 2.8% | 1.3% | 3.4% |

Direction accuracy: raw MLP **47.0%**, no-CNOT MLP **45.0%**, quantum MLP **49.7%**, and always-up baseline **55.0%**.

Stock exposure is the fraction of test intervals holding stock. The guarded quantum strategy holds stock in 5 of 149 intervals. These are exploratory results from one stock and one split.

![Direction accuracy by market condition](results/accuracy.png)

![Portfolio values after transaction costs](results/equity.png)

See [the results summary](results/summary.md). Detailed predictions, positions, returns, metrics, and run settings are saved in `results/`.

## References

- Havlíček, V. et al. (2019). [Supervised learning with quantum-enhanced feature spaces](https://doi.org/10.1038/s41586-019-0980-2). *Nature*, 567, 209–212.
- [Qiskit Statevector documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector)
- [scikit-learn MLPClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [Historical AAPL data from Plotly](https://github.com/plotly/datasets/blob/master/finance-charts-apple.csv)

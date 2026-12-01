"""Quantum Market Guard: a small quantum-feature trading experiment."""

import argparse
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
SOURCE_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/"
    "master/finance-charts-apple.csv"
)
FEATURES = ["return_1d", "trend_5d", "volatility_10d"]
OBSERVABLES = [Pauli("IIZ"), Pauli("IZI"), Pauli("ZII")]


def load_prices(custom_path=None):
    """Download the example once, or read a user-supplied adjusted-price CSV."""
    path = custom_path if custom_path is not None else ROOT / "data" / "aapl.csv"

    if not path.exists():
        if custom_path is not None:
            raise FileNotFoundError(f"CSV does not exist: {path}")

        print("Downloading the historical AAPL example...")
        try:
            with urlopen(SOURCE_URL, timeout=30) as response:
                raw = response.read()
        except OSError as exc:
            raise RuntimeError(
                "Download failed. Check your internet connection, or provide "
                "--csv with Date and adjusted Close columns."
            ) from exc

        source = pd.read_csv(io.BytesIO(raw))
        normalized = source[["Date", "AAPL.Adjusted"]].rename(
            columns={"AAPL.Adjusted": "Close"}
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized.to_csv(path, index=False)
        metadata = {
            "url": SOURCE_URL,
            "price_column": "AAPL.Adjusted",
            "download_sha256": hashlib.sha256(raw).hexdigest(),
        }
        (path.parent / "source.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    prices = pd.read_csv(path, usecols=["Date", "Close"])
    prices["Date"] = pd.to_datetime(prices["Date"], errors="raise")
    prices["Close"] = pd.to_numeric(prices["Close"], errors="raise")
    prices = prices.sort_values("Date").reset_index(drop=True)

    if prices.isna().any().any() or prices["Date"].duplicated().any():
        raise ValueError("Dates and prices must be present; dates must be unique.")
    if not np.isfinite(prices["Close"]).all() or (prices["Close"] <= 0).any():
        raise ValueError("Close must contain finite, positive adjusted prices.")

    return prices, path


def make_samples(prices):
    """Signal at t; execute at t+1 close; earn the t+1 -> t+2 return."""
    returns = prices["Close"].pct_change(fill_method=None)
    data = pd.DataFrame({
        "signal_date": prices["Date"],
        "entry_date": prices["Date"].shift(-1),
        "exit_date": prices["Date"].shift(-2),
        "return_1d": returns,
        "trend_5d": returns.rolling(5).mean(),
        "volatility_10d": returns.rolling(10).std(),
        "trade_return": (
            prices["Close"].shift(-2) / prices["Close"].shift(-1) - 1
        ),
    }).dropna().reset_index(drop=True)

    data["up"] = (data["trade_return"] > 0).astype(int)
    if len(data) < 100:
        raise ValueError("Please provide at least 112 daily price rows.")
    return data


def split_data(data):
    """Chronological 70/30 split; purge overlapping training labels."""
    cut = int(len(data) * 0.7)
    test = data.iloc[cut:].copy()
    candidate_train = data.iloc[:cut]
    train = candidate_train[
        candidate_train["exit_date"] < test["signal_date"].iloc[0]
    ].copy()
    return train, test, len(candidate_train) - len(train)


def make_circuit(angles, use_cnot=True):
    circuit = QuantumCircuit(3)
    for qubit, angle in enumerate(angles):
        circuit.ry(float(angle), qubit)
    if use_cnot:
        circuit.cx(0, 1)
        circuit.cx(1, 2)
    for qubit in range(3):
        circuit.ry(np.pi / 4, qubit)
    return circuit


def quantum_features(angles, use_cnot=True):
    features = []
    for row in angles:
        state = Statevector.from_instruction(make_circuit(row, use_cnot))
        features.append([
            float(state.expectation_value(observable).real)
            for observable in OBSERVABLES
        ])
    return np.asarray(features)


def predict(train_x, train_y, test_x, seed):
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(8, 4),
            activation="tanh",
            solver="lbfgs",
            alpha=1.0,
            max_iter=2000,
            random_state=seed,
        ),
    )
    model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1]


def direction_scores(test, predictions):
    rows = []
    actual = test["up"].to_numpy()
    for regime in ["all", "quiet", "volatile"]:
        mask = (
            np.ones(len(test), dtype=bool)
            if regime == "all"
            else test["regime"].eq(regime).to_numpy()
        )
        y = actual[mask]
        for name, probability in predictions.items():
            predicted = (probability[mask] >= 0.5).astype(int)
            rows.append({
                "model": name,
                "regime": regime,
                "n": len(y),
                "accuracy": accuracy_score(y, predicted) if len(y) else np.nan,
                "balanced_accuracy": (
                    balanced_accuracy_score(y, predicted)
                    if len(np.unique(y)) == 2 else np.nan
                ),
            })
    return pd.DataFrame(rows)


def backtest(market_returns, positions, cost):
    """Full stock exposure or cash; charge costs on changes and final exit."""
    r = np.asarray(market_returns, dtype=float)
    p = np.asarray(positions, dtype=float)
    if (
        r.ndim != 1 or p.shape != r.shape or len(r) == 0
        or not np.isfinite(r).all() or (r <= -1).any()
        or not np.isin(p, [0, 1]).all()
    ):
        raise ValueError("Returns must be finite and > -1; positions must be 0/1.")
    if not np.isfinite(cost) or not 0 <= cost < 1:
        raise ValueError("Cost must be a finite fraction in [0, 1).")

    # Begin in cash. A position change incurs one side of transaction cost.
    turnover = np.abs(np.diff(np.r_[0.0, p]))
    factors = (1 - cost * turnover) * (1 + p * r)

    # Liquidate any remaining stock at the final evaluation close.
    factors[-1] *= 1 - cost * p[-1]
    trade_sides = turnover.copy()
    trade_sides[-1] += p[-1]

    equity = np.r_[1.0, np.cumprod(factors)]
    peaks = np.maximum.accumulate(equity)
    summary = {
        "net_return": float(equity[-1] - 1),
        "gross_return": float(np.prod(1 + p * r) - 1),
        "max_drawdown": float(-(equity / peaks - 1).min()),
        "exposure": float(p.mean()),
        "one_way_trades": int(trade_sides.sum()),
    }
    return equity, factors - 1, trade_sides, summary


def plot_results(equity, scores, output):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in equity.columns.drop("Date"):
        ax.plot(equity["Date"], equity[name], label=name)
    ax.set_title("Historical backtest after transaction costs", loc="left")
    ax.set_ylabel("Portfolio value, initial value = 1")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / "equity.png", dpi=160)
    plt.close(fig)

    groups = ["all", "quiet", "volatile"]
    models = ["raw_mlp", "no_cnot_mlp", "quantum_mlp"]
    labels = ["Raw + MLP", "No CNOT + MLP", "CNOT + MLP"]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, label) in enumerate(zip(models, labels)):
        values = scores[scores["model"].eq(name)].set_index("regime")
        ax.bar(
            x + (i - 1) * 0.24,
            values.loc[groups, "accuracy"],
            width=0.23,
            label=label,
        )
    counts = scores[scores["model"].eq("raw_mlp")].set_index("regime")["n"]
    ax.set_xticks(x, [f"{g.title()}\n(n={counts[g]})" for g in groups])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Direction accuracy")
    ax.set_title("Prediction accuracy by observed market condition", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "accuracy.png", dpi=160)
    plt.close(fig)


def write_summary(output, trading, scores, settings):
    def pct(value):
        return f"{value:.1%}" if np.isfinite(value) else "n/a"

    lines = [
        "# Run results",
        "",
        f"Training samples: {settings['train_rows']}; "
        f"test samples: {settings['test_rows']}; seed: {settings['seed']}.",
        "",
        f"Cost: {settings['cost_bps']:g} basis points per trade side. "
        "All strategies use the same evaluation period.",
        "",
        "## Trading results",
        "",
        "| Strategy | Net return | Gross return | Max drawdown | "
        "Exposure | Trade sides |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in trading.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {pct(row.net_return)} | "
            f"{pct(row.gross_return)} | {pct(row.max_drawdown)} | "
            f"{pct(row.exposure)} | {row.one_way_trades} |"
        )
    lines += [
        "",
        "## Direction prediction",
        "",
        "| Model | Condition | Samples | Accuracy | Balanced accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in scores.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.regime} | {row.n} | "
            f"{pct(row.accuracy)} | {pct(row.balanced_accuracy)} |"
        )
    lines += [
        "",
        "Max drawdown is reported as a positive loss magnitude; smaller is better.",
        "Exposure is the fraction of evaluated intervals holding stock.",
        "Trade sides include entries, exits, and final liquidation.",
        "",
        "This is one historical split of one stock. A higher return in this "
        "run does not establish a reliable trading edge or quantum advantage.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def self_test():
    """Small checks for execution timing, label purging, costs, and circuit output."""
    prices = pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=140),
        "Close": 100.0 + np.arange(140),
    })
    samples = make_samples(prices)
    first = samples.iloc[0]
    assert first["signal_date"] == prices["Date"].iloc[10]
    assert first["entry_date"] == prices["Date"].iloc[11]
    assert first["exit_date"] == prices["Date"].iloc[12]
    np.testing.assert_allclose(
        first["trade_return"],
        prices["Close"].iloc[12] / prices["Close"].iloc[11] - 1,
    )

    changed = prices.copy()
    changed.loc[11, "Close"] *= 1.2
    np.testing.assert_allclose(
        make_samples(changed)[FEATURES].iloc[0],
        samples[FEATURES].iloc[0],
    )
    train, test, _ = split_data(samples)
    assert train["exit_date"].max() < test["signal_date"].min()

    # Start with 1, pay 1%, gain 10%, then exit with another 1% cost.
    equity, _, trades, _ = backtest([0.10, -0.10], [1, 0], 0.01)
    np.testing.assert_allclose(equity, [1.0, 1.089, 1.07811])
    assert trades.sum() == 2

    # A one-interval position must also pay the final exit cost.
    equity, _, trades, _ = backtest([0.10], [1], 0.01)
    np.testing.assert_allclose(equity[-1], 1.07811)
    assert trades.sum() == 2

    _, _, _, metrics = backtest([0.10, -0.10], [1, 1], 0.0)
    np.testing.assert_allclose(metrics["max_drawdown"], 0.10)
    np.testing.assert_allclose(
        quantum_features(np.zeros((1, 3)), use_cnot=False),
        np.full((1, 3), np.cos(np.pi / 4)),
    )
    print("Self-checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not np.isfinite(args.cost_bps) or not 0 <= args.cost_bps < 10000:
        parser.error("--cost-bps must be finite and between 0 and 10000.")

    prices, input_path = load_prices(args.csv)
    data = make_samples(prices)
    train, test, purged = split_data(data)
    if train["up"].nunique() != 2:
        raise ValueError("The training interval must contain up and non-up labels.")

    threshold = float(train["volatility_10d"].median())
    quiet = test["volatility_10d"].to_numpy() <= threshold
    test["regime"] = np.where(quiet, "quiet", "volatile")

    train_x = train[FEATURES].to_numpy()
    test_x = test[FEATURES].to_numpy()
    train_y = train["up"].to_numpy()

    # Fit every transformation on training data only.
    angle_scaler = StandardScaler().fit(train_x)
    train_angles = (np.pi / 2) * np.tanh(angle_scaler.transform(train_x))
    test_angles = (np.pi / 2) * np.tanh(angle_scaler.transform(test_x))

    predictions = {
        "training_majority": np.full(
            len(test), float(train_y.mean() >= 0.5)
        ),
        "always_up": np.ones(len(test)),
        "raw_mlp": predict(train_x, train_y, test_x, args.seed),
    }
    for name, use_cnot in [
        ("no_cnot_mlp", False),
        ("quantum_mlp", True),
    ]:
        predictions[name] = predict(
            quantum_features(train_angles, use_cnot),
            train_y,
            quantum_features(test_angles, use_cnot),
            args.seed,
        )

    raw_up = predictions["raw_mlp"] >= 0.5
    quantum_up = predictions["quantum_mlp"] >= 0.5
    positions = {
        "buy_hold": np.ones(len(test), dtype=int),
        "raw_mlp": raw_up.astype(int),
        "raw_mlp_guard": (raw_up & quiet).astype(int),
        "quantum_mlp": quantum_up.astype(int),
        "quantum_mlp_guard": (quantum_up & quiet).astype(int),
    }

    details = test[[
        "signal_date", "entry_date", "exit_date",
        "trade_return", "up", "volatility_10d", "regime",
    ]].copy()
    for name, probability in predictions.items():
        details[f"{name}_score"] = probability

    equity = pd.DataFrame({
        "Date": [test["entry_date"].iloc[0], *test["exit_date"].tolist()]
    })
    trading_rows = []
    for name, position in positions.items():
        curve, net_returns, trade_sides, metrics = backtest(
            test["trade_return"].to_numpy(),
            position,
            args.cost_bps / 10000,
        )
        equity[name] = curve
        details[f"{name}_position"] = position
        details[f"{name}_net_return"] = net_returns
        details[f"{name}_trade_sides"] = trade_sides
        trading_rows.append({"strategy": name, **metrics})

    scores = direction_scores(test, predictions)
    trading = pd.DataFrame(trading_rows)
    args.out.mkdir(parents=True, exist_ok=True)

    scores.to_csv(args.out / "direction_metrics.csv", index=False)
    trading.to_csv(args.out / "trading_metrics.csv", index=False)
    details.to_csv(
        args.out / "backtest.csv", index=False, date_format="%Y-%m-%d"
    )
    equity.to_csv(
        args.out / "equity.csv", index=False, date_format="%Y-%m-%d"
    )

    settings = {
        "seed": args.seed,
        "cost_bps": args.cost_bps,
        "input_path": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "train_rows": len(train),
        "test_rows": len(test),
        "purged_rows": purged,
        "last_training_label_date": str(train["exit_date"].iloc[-1].date()),
        "first_test_signal_date": str(test["signal_date"].iloc[0].date()),
        "first_execution_date": str(test["entry_date"].iloc[0].date()),
        "final_evaluation_date": str(test["exit_date"].iloc[-1].date()),
        "volatility_threshold": threshold,
        "execution": "signal at t close; execute t+1 close; earn t+1 to t+2",
        "cash_return": 0.0,
        "final_liquidation": True,
        "versions": {
            package: version(package)
            for package in [
                "qiskit", "numpy", "pandas",
                "scipy", "scikit-learn", "matplotlib",
            ]
        },
    }
    (args.out / "run.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(equity, scores, args.out)
    write_summary(args.out, trading, scores, settings)

    print(f"\nTrain: {len(train)} | Test: {len(test)} | Purged: {purged}")
    print(trading.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved charts, metrics, and report to: {args.out.resolve()}")


if __name__ == "__main__":
    main()

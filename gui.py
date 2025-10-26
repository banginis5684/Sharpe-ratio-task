import tkinter as tk
from tkinter import messagebox
from optimizer import run_optimization, simulate_portfolios
import matplotlib.pyplot as plt
import numpy as np

def run_optimizer_gui():
    tickers_text = entry.get()
    if not tickers_text:
        messagebox.showerror("Input Error", "Please enter at least one ticker.")
        return

    assets = [t.strip().upper() for t in tickers_text.split(",")]

    try:
        start_date = start_entry.get()
        end_date = end_entry.get() or None
        best_weights, best_sharpe, returns, excess_returns = run_optimization(assets, start_date, end_date)
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return

    results = simulate_portfolios(returns, excess_returns, assets)

    best_vol = np.sqrt(np.dot(best_weights.T, np.dot(returns.cov() * 252, best_weights)))
    best_return = np.sum(excess_returns.mean() * best_weights) * 252

    # Show popup FIRST
    result_text = f"Best Sharpe Ratio: {best_sharpe:.4f}\n"
    result_text += f"Expected Return: {best_return:.2%}\n"
    result_text += f"Volatility (Risk): {best_vol:.2%}\n\n"
    result_text += "Portfolio Weights:\n"
    for a, w in zip(assets, best_weights):
        result_text += f"{a}: {w:.2%}\n"
    messagebox.showinfo("Optimization Result", result_text)

    # Then show chart
    plt.figure(figsize=(10, 6))
    plt.scatter(results[:, 0], results[:, 1], c=results[:, 2])
    plt.colorbar(label="Sharpe Ratio")
    plt.xlabel("Volatility (Risk)")
    plt.ylabel("Return")
    plt.title("Efficient Frontier")
    plt.scatter(best_vol, best_return, color="red", s=120, label="Best Sharpe")
    plt.legend()
    plt.show()


root = tk.Tk()
root.title("Sharpe Ratio Optimizer")

label = tk.Label(root, text="Enter tickers separated by commas:")
label.pack(pady=10)

entry = tk.Entry(root, width=40)
entry.pack(pady=5)

date_label1 = tk.Label(root, text="Start date (YYYY-MM-DD):")
date_label1.pack(pady=5)
start_entry = tk.Entry(root, width=20)
start_entry.pack(pady=5)

date_label2 = tk.Label(root, text="End date (YYYY-MM-DD or empty):")
date_label2.pack(pady=5)
end_entry = tk.Entry(root, width=20)
end_entry.pack(pady=5)

button = tk.Button(root, text="Optimize", command=run_optimizer_gui)
button.pack(pady=15)

root.mainloop()


import pandas as pd
import matplotlib.pyplot as plt

# Model evaluation results
results = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost"],
    "MAE": [3.07, 2.83],
    "MSE": [13.49, 11.20],
    "RMSE": [3.67, 3.35],
    "R2 Score": [0.9398, 0.9500]
})

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

# Save comparison
results.to_csv("model_comparison_results.csv", index=False)

# Plot comparison
results.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Random Forest vs XGBoost")
plt.ylabel("Error")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("\nComparison completed!")

import pandas as pd
import numpy as np

# ── Example: test dataset ──
# Replace with your actual test dataframe
# Example:
# test_df = pd.read_csv("test.csv")

# ── Generate predictions ──
predictions = loaded_model.predict("/Volumes/workshop/default/dataset/publish_df")

# Convert binary predictions → required labels
income_labels = np.where(
    predictions == 1,
    ">80k",
    "<=80k"
)

# ── Create submission dataframe ──
submission = pd.DataFrame({
    "id": range(1, len(income_labels) + 1),
    "income": income_labels
})

# ── Save submission file ──
submission.to_csv("submission.csv", index=False)

print("submission.csv created successfully.")
print(submission.head())
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr
from torchvision.transforms import ToTensor

from models import build_efficientnet


BIOMASS_DIR = Path(r"C:\Users\au738360\PycharmProjects\BEEomass\01_biomass_model")
MODEL_DIR = BIOMASS_DIR / "01_runs" / "log_biomass_01"
METADATA_CSV = BIOMASS_DIR / "predictions.csv"
WEIGHTS = MODEL_DIR / "selected_model.pt"
IMAGE_ROOT = Path(r"I:\BEE_qg_2026-11-05\01_biomass_model\00_data\02_resized")
BATCH_SIZE = 16


def main():
    df = pd.read_csv(METADATA_CSV, dtype={"INSECT_ID": str})

    is_valid = df["IS_VALID"].astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes"]
    )
    test = df.loc[
        df["SPLIT"].astype(str).str.lower().eq("test") & is_valid
    ].copy().reset_index(drop=True)

    if test.empty:
        raise ValueError("No valid test images found.")

    observed = test["DRYMASS_MG"].to_numpy(dtype=float)
    if not np.isfinite(observed).all() or (observed <= 0).any():
        raise ValueError("Test masses must be positive and finite.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing {len(test)} images on {device}")

    model = build_efficientnet(variant="v2_s", pretrained=False)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    to_tensor = ToTensor()
    predictions_log = []

    for start in range(0, len(test), BATCH_SIZE):
        batch_images = []

        for _, row in test.iloc[start:start + BATCH_SIZE].iterrows():
            image_path = Path(str(row["IMAGE_FILENAME"]))

            if not image_path.is_absolute():
                image_path = IMAGE_ROOT / str(row["DATASET"]) / image_path.name

            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path}")

            with Image.open(image_path) as image:
                batch_images.append(to_tensor(image.convert("RGB")))

        images = torch.stack(batch_images).to(device)

        with torch.inference_mode():
            batch_predictions = model(images).reshape(-1).cpu().numpy()

        predictions_log.extend(batch_predictions.tolist())

    predictions_log = np.asarray(predictions_log, dtype=float)
    predictions_mg = np.exp(predictions_log)

    if not np.isfinite(predictions_mg).all():
        raise ValueError("Model produced non-finite mass predictions.")

    output = test[
        ["IMAGE_FILENAME", "INSECT_ID", "DATASET", "SPLIT", "DRYMASS_MG"]
    ].copy()
    output["PRED_LOG_BIOMASS"] = predictions_log
    output["PRED_DRYMASS_MG"] = predictions_mg

    mass_error = predictions_mg - observed
    log_observed = np.log(observed)

    r2_mass = 1 - np.sum(mass_error ** 2) / np.sum(
        (observed - observed.mean()) ** 2
    )
    r2_log = 1 - np.sum((predictions_log - log_observed) ** 2) / np.sum(
        (log_observed - log_observed.mean()) ** 2
    )

    metrics = pd.DataFrame([{
        "n_images": len(test),
        "n_specimens": test[["DATASET", "INSECT_ID"]].drop_duplicates().shape[0],
        "R2_mass": r2_mass,
        "R2_log_target": r2_log,
        "MAE_mg": np.mean(np.abs(mass_error)),
        "RMSE_mg": np.sqrt(np.mean(mass_error ** 2)),
        "MAPE_percent": 100 * np.mean(np.abs(mass_error) / observed),
        "Spearman_rho": spearmanr(observed, predictions_mg).statistic,
    }])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    predictions_file = MODEL_DIR / f"test_predictions_log_biomass_{timestamp}.csv"
    metrics_file = MODEL_DIR / f"test_metrics_log_biomass_{timestamp}.csv"

    output.to_csv(predictions_file, index=False)
    metrics.to_csv(metrics_file, index=False)

    print("\nTest metrics:")
    print(metrics.to_string(index=False))
    print(f"\nPredictions saved to: {predictions_file}")
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
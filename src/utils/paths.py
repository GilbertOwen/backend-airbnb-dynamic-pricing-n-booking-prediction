from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA_PROCESSED = DATA / "processed"
MODELS_BN = ROOT / "models" / "bn"
MODELS_REG = ROOT / "models" / "regression"
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS_BN.mkdir(parents=True, exist_ok=True)
MODELS_REG.mkdir(parents=True, exist_ok=True)

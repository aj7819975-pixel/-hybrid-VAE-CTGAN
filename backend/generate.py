import os, yaml, argparse, warnings
import pandas as pd

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from src.hybrid_engine import HybridNeuralEngine
from src.reproducibility import get_config_seed, set_global_seed
warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    
    with open("config.yaml", "r") as f: config = yaml.safe_load(f)
    set_global_seed(get_config_seed(config))
    device = config.get("model", {}).get("hybrid_device", "auto")
    engine = HybridNeuralEngine(config, device=device)
    engine.load(config['paths']['models_dir'])
    
    synthetic_df = engine.generate(num_samples=args.samples)
    # Inside generate.py, ensure this line uses "synthetic_dataset.csv"
    out_path = os.path.join(config['paths']['synthetic_data'], "synthetic_dataset.csv")
    synthetic_df.to_csv(out_path, index=False)
    print(f"Generated {args.samples} samples to {out_path}")

if __name__ == "__main__": main()

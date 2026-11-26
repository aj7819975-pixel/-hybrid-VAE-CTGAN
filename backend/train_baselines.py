import gc
import os
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from ctgan import CTGAN
import json
from tqdm import tqdm

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from src.reproducibility import get_config_seed, set_global_seed
from src.csv_reader import read_csv_safe
from src.data_preprocessor import clean_dataset
from src.hybrid_engine import HybridNeuralEngine
from src.resource_monitor import PeakMemoryMonitor
from src.runtime_store import merge_latest_hybrid_metrics

# =====================================================================
# MODEL ARCHITECTURES FOR INDEPENDENT BASELINES
# =====================================================================
class VanillaVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=24):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    def forward(self, z): 
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )
    def forward(self, x): 
        return self.net(x)


def prepare_baseline_data(df, numerical_columns, categorical_columns, device, batch_size):
    """Apply the same measured preprocessing boundary for neural baselines."""
    processed_df = df.copy()
    for column in numerical_columns:
        processed_df[column] = processed_df[column].fillna(processed_df[column].mean())
    for column in categorical_columns:
        processed_df[column] = processed_df[column].fillna("Missing")

    encoded_df = pd.DataFrame(index=processed_df.index)
    scaler = StandardScaler()
    if numerical_columns:
        encoded_df[numerical_columns] = scaler.fit_transform(processed_df[numerical_columns])
    category_groups = []
    for column in categorical_columns:
        # Positional groups avoid ambiguous prefixes in source column names.
        values = processed_df[column].astype(str)
        categories = sorted(values.unique())
        start = len(encoded_df.columns)
        for index, category in enumerate(categories):
            encoded_df[f"category_{len(category_groups)}_{index}"] = (values == category).astype(float)
        category_groups.append((column, start, len(encoded_df.columns), categories))
    encoded_df.attrs.update(scaler=scaler, numeric_columns=list(numerical_columns), category_groups=category_groups)
    data_tensor = torch.FloatTensor(encoded_df.astype("float32").values).to(device)
    loader = DataLoader(TensorDataset(data_tensor), batch_size=batch_size, shuffle=True)
    return processed_df, encoded_df, data_tensor, loader


def mixed_reconstruction_loss(reconstruction, actual, numeric_count, category_groups):
    """Average each field's loss so one-hot width and units cannot dominate."""
    losses = [F.mse_loss(reconstruction[:, i], actual[:, i]) for i in range(numeric_count)]
    losses.extend(
        F.cross_entropy(reconstruction[:, start:end], actual[:, start:end].argmax(dim=1))
        for _, start, end, _ in category_groups
    )
    return torch.stack(losses).mean()


def activate_mixed_output(raw, encoded_df):
    """Give the discriminator numeric values and differentiable one-hot samples."""
    parts = [raw[:, :len(encoded_df.attrs['numeric_columns'])]]
    parts.extend(F.gumbel_softmax(raw[:, start:end], tau=0.7, hard=True, dim=1)
                 for _, start, end, _ in encoded_df.attrs['category_groups'])
    return torch.cat(parts, dim=1)


def decode_baseline_output(raw, encoded_df, original_columns, categorical_logits=False):
    """Restore training units and sample categorical distributions, not argmax modes."""
    output = pd.DataFrame(index=range(len(raw)))
    numeric_columns = encoded_df.attrs['numeric_columns']
    if numeric_columns:
        output[numeric_columns] = encoded_df.attrs['scaler'].inverse_transform(raw[:, :len(numeric_columns)])
    for column, start, end, categories in encoded_df.attrs['category_groups']:
        scores = torch.as_tensor(raw[:, start:end], dtype=torch.float32)
        indices = (torch.multinomial(torch.softmax(scores, dim=1), 1).squeeze(1).numpy()
                   if categorical_logits else scores.argmax(dim=1).numpy())
        output[column] = np.asarray(categories)[indices]
    return output.reindex(columns=original_columns)


def clear_benchmark_cache():
    """Return unused allocations before the next model measurement."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# =====================================================================
# CORE EXECUTION PIPELINE FUNCTION
# =====================================================================
def main(config_data=None, *, training_df=None, num_samples=None, include_gan=True, progress_callback=None):
    print("=== Execution Pipeline: Objective 3 Baseline Architectures ===")
    
    if config_data is None:
        with open("config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
    scoped_run = training_df is not None
    set_global_seed(get_config_seed(config_data))
        
    device = torch.device(config_data.get("model", {}).get("baseline_device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    real_path = os.path.join(config_data["paths"]["raw_data"], config_data["paths"].get("dataset_file", "dataset.csv"))
    synth_dir = config_data["paths"]["synthetic_data"]
    results_dir = config_data["paths"]["results_dir"]
    
    os.makedirs(synth_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    runtime_metrics_path = os.path.join(results_dir, "runtime_metrics.json")
    if os.path.exists(runtime_metrics_path):
        try:
            with open(runtime_metrics_path, "r") as f:
                existing_metrics = json.load(f)
        except Exception:
            existing_metrics = {}
    else:
        existing_metrics = {}
    
    if training_df is None:
        raw_df = read_csv_safe(real_path)
        df, cleaning_report = clean_dataset(raw_df, config_data)
        print(
            f"Cleaning retained {len(df)}/{len(raw_df)} rows and "
            f"{len(df.columns)}/{len(raw_df.columns)} columns."
        )
        splitter = HybridNeuralEngine(config_data, device=str(device))
        training_df, _validation_df, _evaluation_df, _target_column = splitter.training_validation_test_split(df)
        sample_multiplier = max(1, int(config_data.get("model", {}).get("synthetic_sample_multiplier", 5)))
        maximum_samples = len(raw_df) * sample_multiplier
        hybrid_metrics = existing_metrics.get("Hybrid VAE-CTGAN", {})
        hybrid_sample_count = hybrid_metrics.get("Sample Count")
        default_samples = (
            int(hybrid_sample_count)
            if hybrid_metrics.get("Benchmark Scope") == "fit_generate_write"
            and isinstance(hybrid_sample_count, (int, float))
            and int(hybrid_sample_count) >= 1
            else maximum_samples
        )
        if num_samples is None:
            num_samples = default_samples
    elif num_samples is None:
        num_samples = len(training_df) * max(1, int(config_data["model"].get("synthetic_sample_multiplier", 5)))
    if training_df.empty or int(num_samples) < 1:
        raise ValueError("Baseline comparison requires training rows and a positive sample count.")
    num_samples = int(num_samples)
    batch_size = config_data['model'].get('batch_size', 64)
    print(f"Generating {num_samples} rows per baseline model to match the Hybrid workload.")
    
    num_cols = training_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = training_df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    comp_metrics = {}
    # Respect the shared experimental settings; never weaken a comparator to
    # manufacture an advantage for the Hybrid.
    model_config = config_data['model']
    BASELINE_EPOCHS = int(model_config.get('epochs', 100))
    BASELINE_GAN_EPOCHS = int(model_config.get('baseline_gan_epochs', BASELINE_EPOCHS))
    BASELINE_CTGAN_EPOCHS = int(model_config.get('baseline_ctgan_epochs', BASELINE_EPOCHS))
    BASELINE_LATENT_DIM = int(model_config.get('latent_dim', 24))
    BASELINE_NOISE_DIM = int(model_config.get('noise_dim', 64))
    BASELINE_VAE_LR = float(model_config.get('vae_lr', 0.0005))
    BASELINE_GAN_LR = float(model_config.get('gan_lr', 0.0002))
    BASELINE_CTGAN_EMBEDDING_DIM = 128
    BASELINE_CTGAN_GENERATOR_DIM = (128, 128)
    BASELINE_CTGAN_DISCRIMINATOR_DIM = (128, 128)

    epochs = BASELINE_EPOCHS
    latent_dim = BASELINE_LATENT_DIM

    # -----------------------------------------------------------------
    # BASELINE 1: Standard Vanilla VAE
    # -----------------------------------------------------------------
    if progress_callback:
        progress_callback("Standard VAE")
    print("\n[1/3] Training Standard VAE Baseline...")
    start_time = time.perf_counter()
    memory_monitor = PeakMemoryMonitor().start()
    processed_df, encoded_df, data_tensor, loader = prepare_baseline_data(
        training_df, num_cols, cat_cols, device, batch_size
    )
    
    vae = VanillaVAE(input_dim=encoded_df.shape[1], latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=BASELINE_VAE_LR)
    
    vae.train()
    pbar_vae = tqdm(range(epochs), desc="VAE Training", leave=True)
    for epoch in pbar_vae:
        epoch_loss = 0
        for batch in loader:
            x = batch[0]
            optimizer.zero_grad()
            recon, mu, logvar = vae(x)
            reconstruction_loss = mixed_reconstruction_loss(
                recon, x, len(num_cols), encoded_df.attrs['category_groups']
            )
            kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
            beta = float(model_config.get('baseline_vae_beta', 0.01))
            loss = reconstruction_loss + beta * kl_loss
            loss.backward()
            nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
            optimizer.step()
            epoch_loss += loss.item() * len(x)
                
            # Update the progress bar with the average loss for this epoch
        pbar_vae.set_postfix({"Loss": f"{epoch_loss / len(loader.dataset):.4f}"})
            
    vae.eval()
    with torch.no_grad():
        sampled_latent = torch.randn(num_samples, latent_dim).to(device)
        generated_data = vae.decoder(sampled_latent).cpu().numpy()
        
    vae_final = decode_baseline_output(
        generated_data, encoded_df, training_df.columns, categorical_logits=True
    )
            
    vae_final.to_csv(os.path.join(synth_dir, "baseline_vae.csv"), index=False)
    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    memory_used_mb = memory_monitor.stop()
    comp_metrics["Standard VAE"] = {
        "Execution Time (ms)": elapsed_ms,
        "Latency (ms)": round(elapsed_ms / num_samples, 3),
        "Memory Usage (MB)": memory_used_mb,
        "Sample Count": num_samples,
        "Benchmark Scope": "fit_generate_write",
    }
    del vae, optimizer, sampled_latent, generated_data, vae_final, pbar_vae
    del batch, x, recon, mu, logvar, loss, reconstruction_loss, kl_loss
    del processed_df, encoded_df, data_tensor, loader
    clear_benchmark_cache()

    # -----------------------------------------------------------------
    # BASELINE 2: Standard Deep GAN
    # -----------------------------------------------------------------
    if include_gan:
        if progress_callback:
            progress_callback("Standard GAN")
        print("\n[2/3] Training Standard GAN Baseline...")
        start_time = time.perf_counter()
        memory_monitor = PeakMemoryMonitor().start()
        processed_df, encoded_df, data_tensor, loader = prepare_baseline_data(
            training_df, num_cols, cat_cols, device, batch_size
        )
        
        netG = Generator(latent_dim=BASELINE_NOISE_DIM, output_dim=encoded_df.shape[1]).to(device)
        netD = Discriminator(input_dim=encoded_df.shape[1]).to(device)
        optG = optim.Adam(netG.parameters(), lr=BASELINE_GAN_LR, betas=(0.5, 0.999))
        optD = optim.Adam(netD.parameters(), lr=BASELINE_GAN_LR, betas=(0.5, 0.999))
        criterion = nn.BCEWithLogitsLoss()
            
        pbar_gan = tqdm(range(BASELINE_GAN_EPOCHS), desc="GAN Training", leave=True)
        for epoch in pbar_gan:
            epoch_d_loss = 0
            epoch_g_loss = 0
                
            for batch in loader:
                real_x = batch[0]
                b_size = real_x.size(0)
                    
                # Update Discriminator
                netD.zero_grad()
                label = torch.full((b_size,), 1.0, device=device)
                output = netD(real_x).view(-1)
                lossD_real = criterion(output, label)
                lossD_real.backward()
                    
                noise = torch.randn(b_size, BASELINE_NOISE_DIM, device=device)
                fake = activate_mixed_output(netG(noise), encoded_df)
                label.fill_(0.0)
                output = netD(fake.detach()).view(-1)
                lossD_fake = criterion(output, label)
                lossD_fake.backward()
                optD.step()
                    
                # Update Generator
                netG.zero_grad()
                label.fill_(1.0)
                output = netD(fake).view(-1)
                lossG = criterion(output, label)
                lossG.backward()
                optG.step()
                    
                epoch_d_loss += (lossD_real.item() + lossD_fake.item())
                epoch_g_loss += lossG.item()
                    
                # Update the progress bar with both losses
                pbar_gan.set_postfix({
                    "D_Loss": f"{epoch_d_loss / len(loader):.4f}", 
                    "G_Loss": f"{epoch_g_loss / len(loader):.4f}"
                })
                
        with torch.no_grad():
            fake_samples = activate_mixed_output(
                netG(torch.randn(num_samples, BASELINE_NOISE_DIM, device=device)), encoded_df
            ).cpu().numpy()
    
        gan_final = decode_baseline_output(fake_samples, encoded_df, training_df.columns)
                
        gan_final.to_csv(os.path.join(synth_dir, "baseline_gan.csv"), index=False)
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        memory_used_mb = memory_monitor.stop()
        comp_metrics["Standard GAN"] = {
            "Execution Time (ms)": elapsed_ms,
            "Latency (ms)": round(elapsed_ms / num_samples, 3),
            "Memory Usage (MB)": memory_used_mb,
            "Sample Count": num_samples,
            "Benchmark Scope": "fit_generate_write",
        }
        del netG, netD, optG, optD, fake_samples, gan_final, pbar_gan
        del batch, real_x, label, output, lossD_real, noise, fake, lossD_fake, lossG, criterion
        del processed_df, encoded_df, data_tensor, loader
        clear_benchmark_cache()

    # -----------------------------------------------------------------
    # BASELINE 3: Standard CTGAN
    # -----------------------------------------------------------------
    if progress_callback:
        progress_callback("Standard CTGAN")
    print("\n[3/3] Training Standard CTGAN Baseline...")
    start_time = time.perf_counter()
    memory_monitor = PeakMemoryMonitor().start()
    processed_df = training_df.copy()
    for col in num_cols:
        processed_df[col] = processed_df[col].fillna(processed_df[col].mean())
    for col in cat_cols:
        processed_df[col] = processed_df[col].fillna("Missing")
    
    bs = batch_size
        
        # Calculate a pac size that evenly divides the batch size to prevent AssertionError
    pac_size = 10 if bs % 10 == 0 else (8 if bs % 8 == 0 else (4 if bs % 4 == 0 else 2))

    ctgan = CTGAN(
        epochs=BASELINE_CTGAN_EPOCHS,
        batch_size=bs,
        embedding_dim=BASELINE_CTGAN_EMBEDDING_DIM,
        generator_dim=BASELINE_CTGAN_GENERATOR_DIM,
        discriminator_dim=BASELINE_CTGAN_DISCRIMINATOR_DIM,
        generator_lr=BASELINE_GAN_LR,
        discriminator_lr=BASELINE_GAN_LR,
        discriminator_steps=config_data['model'].get('discriminator_steps', 1),
        pac=pac_size, # <-- The crucial fix!
        verbose=True,
        cuda=device.type == "cuda",
        )
    ctgan.fit(processed_df, discrete_columns=cat_cols)
    
    ctgan_final = ctgan.sample(num_samples)
    ctgan_final.to_csv(os.path.join(synth_dir, "baseline_ctgan.csv"), index=False)
    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    memory_used_mb = memory_monitor.stop()
    
    comp_metrics["Standard CTGAN"] = {
        "Execution Time (ms)": elapsed_ms,
        "Latency (ms)": round(elapsed_ms / num_samples, 3),
        "Memory Usage (MB)": memory_used_mb,
        "Sample Count": num_samples,
        "Benchmark Scope": "fit_generate_write",
    }

    # Output profiling telemetry payload for evaluate_baselines context ingestion.
    existing_metrics.update(comp_metrics)
    if not scoped_run:
        existing_metrics = merge_latest_hybrid_metrics(existing_metrics, config_data)
    with open(runtime_metrics_path, "w") as f:
        json.dump(existing_metrics, f, indent=4)
        
    print("\n=== Baseline Initialization Loop Complete! Samples mapped to directory storage. ===")

    

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Standalone script for image model training (SDXL or Flux)
"""

import argparse
import asyncio
import os
import subprocess
import sys
import toml

# Add project root to python path to import modules
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import core.constants as cst
import trainer.constants as train_cst
import trainer.utils.training_paths as train_paths
from core.config.config_handler import save_config_toml
from core.dataset.prepare_diffusion_dataset import prepare_dataset
from core.models.utility_models import ImageModelType


# Mapping model name → config file path
MODEL_CONFIG_MAP = {
    # SDXL Person
    "SG161222/RealVisXL_V4.0": "core/config/base_diffusion_sdxl_Person.toml",
    "ehristoforu/Visionix-alpha": "core/config/base_diffusion_sdxl_Person.toml",
    "ifmain/UltraReal_Fine-Tune": "core/config/base_diffusion_sdxl_Person.toml",
    "GraydientPlatformAPI/realism-engine2-xl": "core/config/base_diffusion_sdxl_Person.toml",

    # SDXL Style
    "zenless-lab/sdxl-aam-xl-anime-mix": "core/config/base_diffusion_sdxl_Style.toml",
    "John6666/nova-anime-xl-pony-v5-sdxl": "core/config/base_diffusion_sdxl_Style.toml",
    "misri/leosamsHelloworldXL_helloworldXL70": "core/config/base_diffusion_sdxl_Style.toml",
    "zenless-lab/sdxl-anima-pencil-xl-v5": "core/config/base_diffusion_sdxl_Style.toml",
    "cagliostrolab/animagine-xl-4.0": "core/config/base_diffusion_sdxl_Style.toml",
    "recoilme/colorfulxl": "core/config/base_diffusion_sdxl_Style.toml",
    "zenless-lab/sdxl-anything-xl": "core/config/base_diffusion_sdxl_Style.toml",
    "OnomaAIResearch/Illustrious-xl-early-release-v0": "core/config/base_diffusion_sdxl_Style.toml",
    "GraydientPlatformAPI/albedobase2-xl": "core/config/base_diffusion_sdxl_Style.toml",
    "fluently/Fluently-XL-Final": "core/config/base_diffusion_sdxl_Style.toml",
    "openart-custom/DynaVisionXL": "core/config/base_diffusion_sdxl_Style.toml",
    "Lykon/dreamshaper-xl-1-0": "core/config/base_diffusion_sdxl_Style.toml",
    "John6666/hassaku-xl-illustrious-v10style-sdxl": "core/config/base_diffusion_sdxl_Style.toml",
    "mann-e/Mann-E_Dreams": "core/config/base_diffusion_sdxl_Style.toml",
    "Corcelio/mobius": "core/config/base_diffusion_sdxl_Style.toml",
    "Lykon/art-diffusion-xl-0.9": "core/config/base_diffusion_sdxl_Style.toml",
    "KBlueLeaf/Kohaku-XL-Zeta": "core/config/base_diffusion_sdxl_Style.toml",
    "stablediffusionapi/omnium-sdxl": "core/config/base_diffusion_sdxl_Style.toml",
    "GHArt/Lah_Mysterious_SDXL_V4.0_xl_fp16": "core/config/base_diffusion_sdxl_Style.toml",
    "misri/zavychromaxl_v90": "core/config/base_diffusion_sdxl_Style.toml",
    "stablediffusionapi/protovision-xl-v6.6": "core/config/base_diffusion_sdxl_Style.toml",
    "dataautogpt3/TempestV0.1": "core/config/base_diffusion_sdxl_Style.toml",
    "zenless-lab/sdxl-blue-pencil-xl-v7": "core/config/base_diffusion_sdxl_Style.toml",
    "bghira/terminus-xl-velocity-v2": "core/config/base_diffusion_sdxl_Style.toml",

    # SDXL Product
    "femboysLover/RealisticStockPhoto-fp16": "core/config/base_diffusion_sdxl_Product.toml",

    # SDXL Baseline
    "stabilityai/stable-diffusion-xl-base-1.0": "core/config/base_diffusion_sdxl_General.toml",
    "dataautogpt3/CALAMITY": "core/config/base_diffusion_sdxl_General.toml",
    "dataautogpt3/ProteusV0.5": "core/config/base_diffusion_sdxl_General.toml",
    "dataautogpt3/ProteusSigma": "core/config/base_diffusion_sdxl_General.toml",

    # Flux Manga
    "dataautogpt3/FLUX-MonochromeManga": "core/config/base_diffusion_flux_Manga.toml",

    # Flux General
    "mikeyandfriends/PixelWave_FLUX.1-dev_03": "core/config/base_diffusion_flux_General.toml",
    "rayonlabs/FLUX.1-dev": "core/config/base_diffusion_flux_General.toml",
    "mhnakif/fluxunchained-dev": "core/config/base_diffusion_flux_General.toml",
}


def create_config(task_id, model_name, model_type, expected_repo_name):
    """Create the diffusion config file"""
    config_template_path = MODEL_CONFIG_MAP.get(model_name)

    if config_template_path is None:
        print(f"WARNING: Model '{model_name}' not found in mapping. Using baseline config.", flush=True)
        config_template_path = (
            "core/config/base_diffusion_sdxl_General.toml" if model_type == "sdxl"
            else "core/config/base_diffusion_flux_General.toml"
        )

    with open(config_template_path, "r") as file:
        config = toml.load(file)

    model_path = train_paths.get_image_base_model_path(model_name)
    config["pretrained_model_name_or_path"] = model_path
    config["train_data_dir"] = train_paths.get_image_training_images_dir(task_id)
    output_dir = train_paths.get_checkpoints_output_path(task_id, expected_repo_name)
    os.makedirs(output_dir, exist_ok=True)
    config["output_dir"] = output_dir

    config_path = os.path.join(train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH, f"{task_id}.toml")
    save_config_toml(config, config_path)
    print(f"Created config at {config_path}", flush=True)
    return config_path


def run_training(model_type, config_path):
    print(f"Starting training with config: {config_path}", flush=True)

    training_command = [
        "accelerate", "launch",
        "--dynamo_backend", "no",
        "--dynamo_mode", "default",
        "--mixed_precision", "bf16",
        "--num_processes", "1",
        "--num_machines", "1",
        "--num_cpu_threads_per_process", "2",
        f"/app/sd-scripts/{model_type}_train_network.py",
        "--config_file", config_path
    ]

    try:
        print("Starting training subprocess...\n", flush=True)
        process = subprocess.Popen(
            training_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="", flush=True)

        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, training_command)

        print("Training subprocess completed successfully.", flush=True)

    except subprocess.CalledProcessError as e:
        print("Training subprocess failed!", flush=True)
        print(f"Exit Code: {e.returncode}", flush=True)
        print(f"Command: {' '.join(e.cmd) if isinstance(e.cmd, list) else e.cmd}", flush=True)
        raise RuntimeError(f"Training subprocess failed with exit code {e.returncode}")


async def main():
    print("---STARTING IMAGE TRAINING SCRIPT---", flush=True)
    parser = argparse.ArgumentParser(description="Image Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--dataset-zip", required=True, help="Link to dataset zip file")
    parser.add_argument("--model-type", required=True, choices=["sdxl", "flux"], help="Model type")
    parser.add_argument("--expected-repo-name", help="Expected repository
import torch
from safetensors.torch import load_file
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTextConfig
from diffusers.loaders.single_file_utils import convert_ldm_clip_checkpoint, convert_open_clip_checkpoint
import os
import json

checkpoint_path = "./models/sd_xl_base_1.0.safetensors"
dump_path = "./models/sdxl-base-1.0"

# Text Encoder 1
te1_path = os.path.join(dump_path, "text_encoder")
te1_config_path = os.path.join(te1_path, "config.json")

# Text Encoder 2
te2_path = os.path.join(dump_path, "text_encoder_2")
te2_config_path = os.path.join(te2_path, "config.json")

print("Loading safetensors...")
if not os.path.exists(checkpoint_path):
    print(f"Error: Checkpoint not found at {checkpoint_path}")
    exit(1)

state_dict = load_file(checkpoint_path)

# TE 1
print("Processing Text Encoder 1...")
if os.path.exists(te1_config_path):
    try:
        with open(te1_config_path, 'r') as f:
            config_dict = json.load(f)
        if "text_config" in config_dict:
            config1 = CLIPTextConfig.from_dict(config_dict["text_config"])
        else:
            config1 = CLIPTextConfig.from_dict(config_dict)
            
        text_encoder1 = CLIPTextModel(config1)
        
        # Extract weights
        te1_state_dict = convert_ldm_clip_checkpoint(state_dict)
        
        # Load
        m, u = text_encoder1.load_state_dict(te1_state_dict, strict=False)
        print(f"TE1 missing keys: {len(m)}, unexpected keys: {len(u)}")
        if len(m) > 0:
            print(f"Sample missing: {m[:5]}")
        
        text_encoder1.save_pretrained(te1_path)
        print("Text Encoder 1 saved.")
    except Exception as e:
        print(f"Error processing TE1: {e}")
else:
    print(f"Config for TE1 not found at {te1_config_path}")

# TE 2
print("Processing Text Encoder 2...")
if os.path.exists(te2_config_path):
    try:
        with open(te2_config_path, 'r') as f:
            config_dict = json.load(f)
        if "text_config" in config_dict:
            config2 = CLIPTextConfig.from_dict(config_dict["text_config"])
        else:
            config2 = CLIPTextConfig.from_dict(config_dict)

        text_encoder2 = CLIPTextModelWithProjection(config2)
        
        # Extract weights
        te2_state_dict = convert_open_clip_checkpoint(
            text_encoder2, 
            state_dict, 
            prefix="conditioner.embedders.1.model."
        )
        
        # Load
        m, u = text_encoder2.load_state_dict(te2_state_dict, strict=False)
        print(f"TE2 missing keys: {len(m)}, unexpected keys: {len(u)}")
        if len(m) > 0:
            print(f"Sample missing: {m[:5]}")
            
        text_encoder2.save_pretrained(te2_path)
        print("Text Encoder 2 saved.")
    except Exception as e:
        print(f"Error processing TE2: {e}")
else:
    print(f"Config for TE2 not found at {te2_config_path}")

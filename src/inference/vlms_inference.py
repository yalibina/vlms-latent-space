import torch

from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoProcessor, AutoImageProcessor, AutoModel
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


from tqdm import tqdm
import os
import random
import json
from pathlib import Path
from copy import deepcopy

from collections import defaultdict


def extract_patch_embeds(loader, vision_encoder, projector, image_processor, N, T, D_enc, D_proj, model='llava', ds = 'coco'):
    # For LLaVA & PaliGemma2
    patch_enc_mm = np.memmap(f"patch_enc_{model}_{ds}.dat", dtype="float16", mode="w+", shape=(N, T, D_enc))
    patch_proj_mm = np.memmap(f"patch_proj_{model}_{ds}.dat", dtype="float16", mode="w+", shape=(N, T, D_proj))
    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader):
            B = len(batch)
            images = [s["image"] for s in batch]
            inputs = image_processor(
                    images=images,
                    return_tensors="pt"
                ).pixel_values.to(device)
            enc_outputs = vision_encoder(inputs)
    
            patched = enc_outputs.last_hidden_state
            proj_outputs = projector(patched)
    
            patch_enc_mm[idx:idx+B]  = patched.cpu().numpy()
            patch_proj_mm[idx:idx+B] = proj_outputs.cpu().numpy()
    
            idx += B


def extract_patch_embeds_aya(loader, vision_encoder, projector, image_processor, N, T_enc, T_proj, D_enc, D_proj, model='aya', ds = 'coco'):
    patch_enc_mm = np.memmap(f"patch_enc_{model}_{ds}.dat", dtype="float16", mode="w+", shape=(N, T_enc, T_enc, D_enc))
    patch_proj_mm = np.memmap(f"patch_proj_{model}_{ds}.dat", dtype="float16", mode="w+", shape=(N, T_proj, T_proj, D_proj))
    
    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader):
            B = len(batch)
            images = [s["image"] for s in batch]
            inputs = image_processor(
                    images=images,
                    return_tensors="pt"
                ).pixel_values.to(device)
            enc_outputs = vision_encoder(inputs) 
            patched = enc_outputs.last_hidden_state
            patched_view = patched.view(B, T_enc, T_enc, D_enc)
            proj_outputs = projector(patched)
    
            patch_enc_mm[idx:idx+B]  = patched_view.cpu().numpy()
            patch_proj_mm[idx:idx+B] = proj_outputs.cpu().numpy()
    
            idx += B
            
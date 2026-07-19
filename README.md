# Visual Embeddings Space EDA
Supplementary code for the bachelor's thesis "Visual Embeddings Space EDA".

Full text and results can be found [here](https://drive.google.com/drive/folders/1d_8SyjoMxY916o5WDjg0llusvb4QisYN?usp=sharing).

## Project structure
```
vlms-latent-space/
├── src/
│   ├── inference/
│   │   ├── encoders_inference.py      # Functions to inference image encoders
│   │   └── vlms_inference.py          # Functions to inference VLMs
│   ├── notebooks/
│   │   ├── encoders_analysis.ipynb    # Image encoders analysis pipeline
│   │   └── vlms_finetune.ipynb        # VLMs projector-only finetuning pipeline and inference
│   ├── vlm_analysis/patch/            # Functions for analyzing representations
│   │   ├── analyze.py                 # Full pipeline to compare pre/post projector geometry
│   │   ├── global_geom.py            
│   │   ├── helpers.py
│   │   ├── local_geom.py
│   │   └── probing.py
│   ├── datasets.py                    # Unified dataset class and datasets loaders
├── .gitignore
├── requirements.txt
└── README.md
```

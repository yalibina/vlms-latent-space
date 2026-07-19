import numpy as np
from torch.utils.data import DataLoader

def extract_embeddings(
    model,
    processor,
    dataloader,
    device="cuda",
    batch_size=32,
    pooling="native", # "cls", "mean" or "native"
    normalize=True
):

    all_embeddings = []
    all_meta = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = [s["image"] for s in batch]

            inputs = processor(
                images=images,
                return_tensors="pt"
            ).to(device)

            outputs = model(**inputs)

            # ---- pooling ----
            if pooling == "cls":
                emb = outputs.last_hidden_state[:, 0]
            elif pooling == "mean":
                emb = outputs.last_hidden_state.mean(dim=1)
            elif pooling == "native":
                emb = outputs.pooler_output
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            if normalize:
                emb = torch.nn.functional.normalize(emb, dim=1)

            all_embeddings.append(emb.cpu().numpy())

            for s in batch:
                all_meta.append({
                    "id": s["id"],
                    "dataset": s["dataset"],
                    "labels": s["labels"],
                    "meta": s['meta']
                })

    return np.concatenate(all_embeddings), all_meta


def extract_embeddings_timm(
    model,
    transform,
    dataloader,
    device="cuda",
    pooling="native",  # "cls", "mean", "native"
    normalize=True
):
    model.eval().to(device)

    all_embeddings = []
    all_meta = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = [s["image"] for s in batch]

            # timm expects tensor images
            inputs = torch.stack([transform(img) for img in images]).to(device)

            # ---- feature extraction ----
            if pooling == "native":
                # timm DINO: forward() already returns global embedding
                emb = model(inputs)

            else:
                feats = model.forward_features(inputs)

                # Case 1: feats is a dict (common for DINO)
                if isinstance(feats, dict):
                    if pooling == "cls":
                        emb = feats["x_norm_clstoken"]
                    elif pooling == "mean":
                        emb = feats["x_norm_patchtokens"].mean(dim=1)
                    else:
                        raise ValueError(pooling)

                # Case 2: feats is a tensor (B, N, D)
                else:
                    if pooling == "cls":
                        emb = feats[:, 0]
                    elif pooling == "mean":
                        emb = feats.mean(dim=1)
                    else:
                        raise ValueError(pooling)

            if normalize:
                emb = F.normalize(emb, dim=1)

            all_embeddings.append(emb.cpu().numpy())

            for s in batch:
                all_meta.append({
                    "id": s["id"],
                    "dataset": s["dataset"],
                    "labels": s["labels"],
                    "meta": s["meta"]
                })

    return np.concatenate(all_embeddings), all_meta
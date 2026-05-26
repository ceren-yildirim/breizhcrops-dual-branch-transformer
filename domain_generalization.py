"""
Domain generalization: cross-validation with a discrepancy loss that penalizes
distributional shift between source and target domain features.
Run with: python domain_generalization.py -n <0|1|2|3>
"""
import argparse
import os
import breizhcrops as bzh
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from module.transformer import DomainTransformer
from utils import train_epoch_domain, evaluate_domain, compute_metrics

parser = argparse.ArgumentParser()
parser.add_argument('-n', '--cv_num', type=int, required=True,
                    help='Index of the held-out region (0=frh01, 1=frh02, 2=frh03, 3=frh04)')
args = parser.parse_args()

# ── Hyperparameters ────────────────────────────────────────────────────────────
EPOCHS = 3
BATCH_SIZE = 20
LR = 0.001
WEIGHT_DECAY = 0.01
DISCREPANCY_WEIGHT = 0.1
D_MODEL = 128
D_HIDDEN = 1024
Q, V, H, N = 4, 4, 2, 2
SEQUENCE_LENGTH = 45
N_DIMS = 13

# ── Data ───────────────────────────────────────────────────────────────────────
datasets = [
    bzh.BreizhCrops(region=r, level="L1C")
    for r in ("frh01", "frh02", "frh03", "frh04")
]

train_set = torch.utils.data.ConcatDataset(
    [ds for i, ds in enumerate(datasets) if i != args.cv_num]
)
test_set = datasets[args.cv_num]

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

# ── Model ──────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DomainTransformer(
    d_model=D_MODEL, d_hidden=D_HIDDEN,
    d_feature=SEQUENCE_LENGTH, d_timestep=N_DIMS,
    q=Q, v=V, h=H, N=N,
    class_num=len(datasets[0].classes),
).to(device)
optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
criterion = torch.nn.CrossEntropyLoss()

# ── Training loop ──────────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
cv_scores = []
for epoch in range(EPOCHS):
    train_loss, disc_loss = train_epoch_domain(
        model, train_loader, criterion, optimizer, device,
        discrepancy_weight=DISCREPANCY_WEIGHT,
    )
    test_loss, y_true, y_pred, *_ = evaluate_domain(model, test_loader, criterion, device)

    scores = compute_metrics(y_true, y_pred)
    scores_msg = ", ".join(f"{k}={v:.2f}" for k, v in scores.items())
    tl = train_loss.cpu().mean().item()
    el = test_loss.cpu().mean().item()
    print(f"[frh0{args.cv_num + 1}] Epoch {epoch + 1}: train_loss={tl:.2f}, test_loss={el:.2f}  {scores_msg}")

    scores.update(test_dataset=f"frh0{args.cv_num + 1}", epoch=epoch + 1,
                  train_loss=tl, test_loss=el)
    if disc_loss is not None:
        dl = disc_loss.cpu().mean().item()
        scores["discrepancy_loss"] = dl
        print(f"  discrepancy_loss={dl:.4f}")

    cv_scores.append(scores)

pd.DataFrame(cv_scores).to_csv(
    f"outputs/test-{args.cv_num + 1}_scores_domainGeneralization.csv", index=False
)

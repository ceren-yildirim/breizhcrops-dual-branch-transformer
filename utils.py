import sklearn.metrics
import torch
from tqdm import tqdm


def compute_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    yt = y_true.cpu().numpy()
    yp = y_pred.cpu().numpy()
    return dict(
        accuracy=sklearn.metrics.accuracy_score(yt, yp),
        kappa=sklearn.metrics.cohen_kappa_score(yt, yp),
        f1_micro=sklearn.metrics.f1_score(yt, yp, average="micro"),
        f1_macro=sklearn.metrics.f1_score(yt, yp, average="macro"),
        f1_weighted=sklearn.metrics.f1_score(yt, yp, average="weighted"),
        recall_micro=sklearn.metrics.recall_score(yt, yp, average="micro"),
        recall_macro=sklearn.metrics.recall_score(yt, yp, average="macro"),
        recall_weighted=sklearn.metrics.recall_score(yt, yp, average="weighted"),
        precision_micro=sklearn.metrics.precision_score(yt, yp, average="micro"),
        precision_macro=sklearn.metrics.precision_score(yt, yp, average="macro"),
        precision_weighted=sklearn.metrics.precision_score(yt, yp, average="weighted"),
    )


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    losses = []
    with tqdm(enumerate(dataloader), total=len(dataloader), leave=True) as pbar:
        for _, batch in pbar:
            optimizer.zero_grad()
            x, y_true, _ = batch
            loss = criterion(model(x.to(device)), y_true.to(device))
            loss.backward()
            optimizer.step()
            pbar.set_description(f"train loss={loss:.2f}")
            losses.append(loss.detach())
    return torch.stack(losses)


def train_epoch_domain(model, dataloader, criterion, optimizer, device, discrepancy_weight=0.1):
    model.train()
    losses, disc_losses = [], []
    with tqdm(enumerate(dataloader), total=len(dataloader), leave=True) as pbar:
        for _, batch in pbar:
            optimizer.zero_grad()
            x, y_true, _ = batch
            outputs, x_ts, _ = model(x.to(device))
            loss = criterion(outputs, y_true.to(device))
            losses.append(loss.detach())

            if len(x) > 1:
                mid = len(x) // 2
                disc_loss = model.calculate_discrepancy_loss(x_ts[:mid], x_ts[mid : mid * 2])
                loss = loss + discrepancy_weight * disc_loss
                disc_losses.append(disc_loss.detach())

            loss.backward()
            optimizer.step()
            pbar.set_description(f"train loss={loss:.2f}")

    return torch.stack(losses), torch.stack(disc_losses) if disc_losses else None


def evaluate(model, dataloader, criterion, device):
    model.eval()
    losses, y_trues, y_preds, y_scores, field_ids = [], [], [], [], []
    with torch.no_grad():
        with tqdm(enumerate(dataloader), total=len(dataloader), leave=True) as pbar:
            for _, batch in pbar:
                x, y_true, field_id = batch
                logits = model(x.to(device))
                loss = criterion(logits, y_true.to(device))
                pbar.set_description(f"test loss={loss:.2f}")
                losses.append(loss.detach())
                y_trues.append(y_true)
                y_preds.append(logits.argmax(-1))
                y_scores.append(logits.exp())
                field_ids.append(field_id)
    return (
        torch.stack(losses),
        torch.cat(y_trues),
        torch.cat(y_preds),
        torch.cat(y_scores),
        torch.cat(field_ids),
    )


def evaluate_domain(model, dataloader, criterion, device):
    model.eval()
    losses, y_trues, y_preds, y_scores, field_ids = [], [], [], [], []
    with torch.no_grad():
        with tqdm(enumerate(dataloader), total=len(dataloader), leave=True) as pbar:
            for _, batch in pbar:
                x, y_true, field_id = batch
                logits, _, _ = model(x.to(device))
                loss = criterion(logits, y_true.to(device))
                pbar.set_description(f"test loss={loss:.2f}")
                losses.append(loss.detach())
                y_trues.append(y_true)
                y_preds.append(logits.argmax(-1))
                y_scores.append(logits.exp())
                field_ids.append(field_id)
    return (
        torch.stack(losses),
        torch.cat(y_trues),
        torch.cat(y_preds),
        torch.cat(y_scores),
        torch.cat(field_ids),
    )

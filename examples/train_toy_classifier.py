"""
Example: using kaggle_ckpt in a Kaggle training notebook.

Copy this pattern into a Kaggle notebook cell. It works unchanged whether
you're running on Kaggle, Colab, or locally -- get_paths()/CheckpointManager
auto-detect the environment.
"""
import torch
import torch.nn as nn
import torch.optim as optim

from kaggle_ckpt import CheckpointManager, CheckpointConfig, EMA


# --- A toy model/data setup, replace with your real training code ---
class ToyClassifier(nn.Module):
    def __init__(self, in_dim=16, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def fake_batch(batch_size=8, in_dim=16, num_classes=3):
    x = torch.randn(batch_size, in_dim)
    y = torch.randint(0, num_classes, (batch_size,))
    return x, y


def main():
    model = ToyClassifier()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    ema = EMA(model, decay=0.999)

    cfg = CheckpointConfig(
        experiment_name="toy_classifier_demo",
        monitor="val_acc",
        mode="max",
        save_epoch_checkpoints=True,
        save_epoch_every=2,
        keep_last_n_checkpoints=3,
        use_ema=True,
        ema_decay=0.999,
    )
    ckpt = CheckpointManager(cfg)

    num_epochs = 10
    for epoch in range(1, num_epochs + 1):
        model.train()
        x, y = fake_batch()
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        ema.update()

        # fake validation
        model.eval()
        with torch.no_grad():
            xv, yv = fake_batch()
            val_acc = (model(xv).argmax(-1) == yv).float().mean().item()

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema_shadow": ema.state_dict(),
        }
        ckpt.save_epoch(epoch, state, metrics={"val_acc": val_acc, "train_loss": loss.item()})

    # Promote best model + metrics + logs to /kaggle/working
    ckpt.copy_final_artifacts(
        metrics={"final_val_acc": val_acc},
        train_log=ckpt.metrics.get_history(),
        class_names=["class_a", "class_b", "class_c"],
        config_dict={"lr": 1e-3, "epochs": num_epochs},
    )

    print(ckpt.get_summary())

    # Later, e.g. in an inference notebook:
    inference_model = ToyClassifier()
    checkpoint = ckpt.load_best()
    ckpt.load_model_weights(inference_model, checkpoint=checkpoint, use_ema=True)


if __name__ == "__main__":
    main()

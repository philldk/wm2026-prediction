import torch
import torch.nn as nn


FEATURE_DIM = 11   # Features pro Team (siehe features.py)


class TeamEncoder(nn.Module):
    """Gemeinsamer Encoder für ein einzelnes Team."""

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dims: list[int] = [64, 32]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScorePredictorNet(nn.Module):
    """
    Siamese-Netzwerk: beide Teams laufen durch denselben Encoder,
    danach werden die Repräsentationen kombiniert.
    Ausgabe: erwartete Tore (Poisson-Lambda) für jedes Team.
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        encoder_hidden: list[int] = [64, 32],
        interaction_hidden: list[int] = [64, 32],
    ):
        super().__init__()
        self.encoder = TeamEncoder(feature_dim, encoder_hidden)
        enc_out = self.encoder.out_dim

        # +1 für das "neutral ground"-Flag
        inter_in = enc_out * 2 + 1
        layers: list[nn.Module] = []
        prev = inter_in
        for h in interaction_hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        self.interaction = nn.Sequential(*layers)

        # Poisson-Lambda muss positiv sein → Softplus
        self.head_home = nn.Sequential(nn.Linear(prev, 1), nn.Softplus())
        self.head_away = nn.Sequential(nn.Linear(prev, 1), nn.Softplus())

    def forward(
        self,
        home_feat: torch.Tensor,
        away_feat: torch.Tensor,
        neutral: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(home_feat)
        a = self.encoder(away_feat)
        combined = torch.cat([h, a, neutral.unsqueeze(1)], dim=1)
        inter = self.interaction(combined)
        lam_home = self.head_home(inter).squeeze(1)
        lam_away = self.head_away(inter).squeeze(1)
        return lam_home, lam_away


def poisson_nll_loss(
    lam_home: torch.Tensor,
    lam_away: torch.Tensor,
    true_home: torch.Tensor,
    true_away: torch.Tensor,
) -> torch.Tensor:
    """
    Poisson Negative Log-Likelihood Loss.
    Ideale Verlustfunktion für ganzzahlige Zähldaten (Tore).
    L = lambda - k * log(lambda)   (log(k!) ist konstant, wird ignoriert)
    """
    eps = 1e-8
    loss_h = lam_home - true_home * torch.log(lam_home + eps)
    loss_a = lam_away - true_away * torch.log(lam_away + eps)
    return (loss_h + loss_a).mean()

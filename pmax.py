import torch
import torch.nn as nn
import torch.nn.init as init
from torch.autograd import Variable
import tools
from torch import distributions as torchd

class View(nn.Module):
    def __init__(self, size):
        super(View, self).__init__()
        self.size = size

    def forward(self, tensor):
        return tensor.view(self.size)

#==============================================================================
# Encoder
#==============================================================================

class Encoder(nn.Module):
    def __init__(
        self,
        z_dim: int = 10,
        nc: int = 3
    ):
        super().__init__()
        self.z_dim = z_dim
        self.nc = nc
        self.output_dim = 256
        self.encoder = nn.Sequential(
            nn.Conv2d(nc, 32, 4, 2, 1),          # B,  32, 32, 32
            nn.ELU(True),
            nn.Conv2d(32, 32, 4, 2, 1),          # B,  32, 16, 16
            nn.ELU(True),
            nn.Conv2d(32, 64, 4, 2, 1),          # B,  64,  8,  8
            nn.ELU(True),
            nn.Conv2d(64, 64, 4, 2, 1),          # B,  64,  4,  4
            nn.ELU(True),
            nn.Conv2d(64, 256, 4, 1),            # B, 256,  1,  1
            nn.ELU(True),
            View((-1, 256*1*1)),                 # B, 256
            nn.Linear(256, z_dim)
        )
        self.weight_init()

    def weight_init(self):
        for block in self._modules:
            for m in self._modules[block]:
                kaiming_init(m)

    def _encode(self, x):
        return self.encoder(x)
        

    def forward(self, x: torch.Tensor, pred=False) -> torch.Tensor:
        if pred:
            x_img = x['image'][:6].reshape((-1,) + tuple(x['image'][:6].shape[-3:]))
            # kan asalnya imej itu x,y,channel; ini jadi channel,x,y biar manut cara cnn
            x_img = x_img.permute(0, 3, 1, 2)
        else:
            x_img = x['image'].reshape((-1,) + tuple(x['image'].shape[-3:]))
            x_img = x_img.permute(0, 3, 1, 2)

        embedding = self._encode(x_img)

        # Keep the CNN output flattened as [B*T, output_dim].
        # WorldModel applies the learned projection to [B*T, z_dim].
        # if embedding.ndim != 2 or embedding.shape[-1] != self.output_dim:
        #     raise RuntimeError(
        #         f"Expected encoder output [N, {self.output_dim}], "
        #         f"got {tuple(embedding.shape)}"
        #     )
        return embedding

#==============================================================================
# Decoder
#==============================================================================

class Decoder(nn.Module):
    def __init__(
        self,
        shape,
        feat_size,
        z_dim: int = 10,
        nc: int = 3
    ):
        super().__init__()
        self._shape = tuple(shape)
        self.z_dim = z_dim
        self.nc = nc

        self.feat_to_decoder = nn.Sequential(
            nn.Linear(feat_size, z_dim),
            nn.ELU(True),
        )

        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 256),               # B, 256
            View((-1, 256, 1, 1)),               # B, 256,  1,  1
            nn.ELU(True),
            nn.ConvTranspose2d(256, 64, 4),      # B,  64,  4,  4
            nn.ELU(True),
            nn.ConvTranspose2d(64, 64, 4, 2, 1), # B,  64,  8,  8
            nn.ELU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), # B,  32, 16, 16
            nn.ELU(True),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), # B,  32, 32, 32
            nn.ELU(True),
            nn.ConvTranspose2d(32, nc, 4, 2, 1),  # B, nc, 64, 64
        )

        self.weight_init()

    def weight_init(self):
        for block in self._modules:
            for m in self._modules[block]:
                kaiming_init(m)

    def _decode(self, z):
        return self.decoder(z)

    def forward(self, feature: torch.Tensor):
        """Return a continuous image distribution with channels-last event shape.

        The world model expects image heads to expose log_prob() and mode().
        For feature [B, T, F], the returned distribution has event shape
        [T, H, W, C] per batch item.
        """
        z = self.feat_to_decoder(feature)
        x_recon = self._decode(z)

        # Restore all leading feature dimensions, then convert NCHW -> NHWC.
        mean = x_recon.reshape(feature.shape[:-1] + self._shape)
        channel_axis = mean.ndim - len(self._shape)
        # For [B, T, C, H, W], move C behind H and W:
        # [B, T, C, H, W] -> [B, T, H, W, C].
        if len(self._shape) != 3:
            raise RuntimeError(
                f"Expected a 3D image shape (C, H, W), got {self._shape}"
            )
        mean = mean.movedim(channel_axis, -1)

        distribution = torchd.independent.Independent(
            torchd.normal.Normal(mean, 1.0),
            len(self._shape),
        )
        return tools.ContDist(distribution)

#==============================================================================
# Predictability-minimization predictors
#==============================================================================

class SingleCoordinatePredictor(nn.Module):
    """Predict one latent coordinate from all the other coordinates using 1D convolutions."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            nn.Linear(hidden_dim, 1)
        )

    def forward(self, other_coordinates: torch.Tensor) -> torch.Tensor:
        # [B, N-1] -> [B, 1, N-1]
        x = other_coordinates.unsqueeze(1)

        # [B, 1]
        return self.net(x)

class PredictabilityMinimizationPredictor(nn.Module):
    """
    A bank of N predictors. Predictor i receives z with coordinate i removed
    and returns an estimate of coordinate i.

    Input:  z [B, N]
    Output: predictions [B, N]
    """
    def __init__(self, latent_dim: int = 20, hidden_dim: int = 128):
        super().__init__()
        if latent_dim < 2:
            raise ValueError("PM predictors need latent_dim >= 2.")
        self.latent_dim = latent_dim
        self.predictors = nn.ModuleList([
            SingleCoordinatePredictor(latent_dim - 1, hidden_dim)
            for _ in range(latent_dim)
        ])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected z with shape [B, {self.latent_dim}], got {tuple(z.shape)}"
            )

        predictions = []
        for i, predictor in enumerate(self.predictors):
            z_without_i = torch.cat((z[:, :i], z[:, i + 1:]), dim=1)
            predictions.append(predictor(z_without_i))
        return torch.cat(predictions, dim=1)

    @staticmethod
    def batch_mean(z: torch.Tensor) -> torch.Tensor:
        """One mean per latent coordinate, averaged over the batch axis."""
        return z.mean(dim=0, keepdim=True)

    def predictor_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Predictor's supervised-within-the-model objective:
        predict the actual omitted latent coordinate z_i.
        """
        prediction = self(z)
        return 0.5 * ((prediction - z) ** 2).sum(dim=1).mean()

    def independence_objective(self, z: torch.Tensor) -> torch.Tensor:
        """
        Schmidhuber's H-style objective: predictions should approach each
        coordinate's unconditional mean. This is an encoder-side objective
        when the predictors are sufficiently well trained.
        """
        prediction = self(z)
        z_bar = self.batch_mean(z)
        return 0.5 * ((prediction - z_bar) ** 2).sum(dim=1).mean()

def kaiming_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        init.kaiming_normal(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.fill_(0)


def normal_init(m, mean, std):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        m.weight.data.normal_(mean, std)
        if m.bias.data is not None:
            m.bias.data.zero_()
    elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
        m.weight.data.fill_(1)
        if m.bias.data is not None:
            m.bias.data.zero_()
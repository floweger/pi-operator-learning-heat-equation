"""Operator networks for the steady diffusion problem.

DeepONet: branch and trunk networks with a dot-product output, evaluated at
arbitrary coordinates.
FNO: Fourier neural operator, evaluated on a uniform grid (used for PINO).

Both return the solution in normalized units, u_n = (u - u_mean) / u_std.
The boundary condition is not built into either model; it is a loss term
(soft constraint, see losses.boundary_loss and losses.boundary_loss_grid).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def mlp(in_dim: int, hidden: int, out_dim: int, n_layers: int) -> nn.Sequential:
    """A fully connected network with tanh activations.
    
    n_layers counts hidden layers. tanh is required because the physics
    residual takes second derivatives of the output via autograd.
    """
    layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
    for _ in range(n_layers - 1):
        layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.Tanh())
    layers.append(nn.Linear(hidden, out_dim))

    return nn.Sequential(*layers)

class DeepONet(nn.Module):
    """Maps a kappa field to the solution evaluated at arbitrary coordinates.
    
    Branch: (batch, n_sensors) -> (batch, p)
    Trunk:  (n_points, 2)      -> (n_points, p)
    Output: (batch, n_points)

    trunk_kappa: if True, the trunk also receives the normalized kappa at the
    query point, so the basis functions become t_k(x, kappa(x)) and depend on
    the field locally. The output stays linear in the trunk functions. Then
    forward needs kappa_n at the query points, (batch, n_points), and the trunk
    output differs per field: (batch, n_points, p). Only forward supports this
    (grid residual); forward_pointwise (autograd residual) does not, because the
    derivatives would also need the derivatives of kappa.
    """

    def __init__(self, n_sensors: int, p: int = 100,
                 branch_hidden: int = 50, trunk_hidden: int = 50,
                 n_layers: int = 5, trunk_kappa: bool = False):
        super().__init__()
        
        self.trunk_kappa = trunk_kappa
        self.branch = mlp(in_dim=n_sensors, hidden=branch_hidden, out_dim=p, n_layers=n_layers)
        self.trunk = mlp(in_dim=3 if trunk_kappa else 2, hidden=trunk_hidden, out_dim=p,
                         n_layers=n_layers)

        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_input, coords, kappa_n=None):
        """branch_input: (batch, n_sensors), coords: (n_points, 2).

        kappa_n: (batch, n_points), normalized kappa at the coords; required
        if and only if trunk_kappa is True.
        """
        b = self.branch(branch_input)
        if not self.trunk_kappa:
            if kappa_n is not None:
                raise ValueError("kappa_n given, but the model was built without trunk_kappa")
            t = self.trunk(coords)
            o = b @ t.T
            return o + self.bias
        if kappa_n is None:
            raise ValueError("trunk_kappa needs kappa_n at the query points")
        xy = coords.unsqueeze(0).expand(b.shape[0], -1, -1)  # (batch, n_points, 2)
        t = self.trunk(torch.cat((xy, kappa_n.unsqueeze(-1)), dim=-1))  # (batch, n_points, p)
        o = torch.einsum("bp,bnp->bn", b, t)
        return o + self.bias

    def forward_pointwise(self, branch_input, coords):
        """branch_input: (batch, n_sensors), coords: (batch, n_points, 2) -> (batch, n_points)."""
        if self.trunk_kappa:
            raise NotImplementedError("trunk_kappa is only supported with the grid residual")
        b = self.branch(branch_input)  # (batch, p)
        t = self.trunk(coords.reshape(-1, 2))  # (batch*n_points, p)
        t = t.reshape(coords.shape[0], coords.shape[1], -1)  # (batch, n_points, p)
        o = torch.einsum("bp,bnp->bn", b, t)  # (batch, n_points)
        return o + self.bias

class SpectralConv2d(nn.Module):
    """2D Fourier layer. See https://arxiv.org/abs/2010.08895."""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input, weights):
        """Complex multiplication."""
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1, 
            dtype=torch.cfloat, device=x.device
        )

        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2
        )

        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class FNO(nn.Module):
    """2D Fourier neural operator for the steady diffusion equation.

    kappa_n: (batch, Nx, Ny, 1), normalized log kappa on the grid
    coords:  (batch, Nx, Ny, 2), grid coordinates (x in channel 0)
    Output:  (batch, Nx, Ny, 1), u_n on the same grid
    """
    def __init__(self, modes1=12, modes2=12, width=32, pad=8, n_layers=4):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.pad = pad
        self.n_layers = n_layers

        self.fc0 = nn.Linear(3, self.width)

        self.convs = nn.ModuleList([
            SpectralConv2d(self.width, self.width, self.modes1, self.modes2) for _ in range(self.n_layers)
        ])
        self.ws = nn.ModuleList([
            nn.Conv2d(self.width, self.width, 1) for _ in range(self.n_layers)
        ])

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, kappa_n, coords):
        x = torch.cat((kappa_n, coords), dim=-1)  # (batchsize, size_x, size_y, 3)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)

        x = F.pad(x, [0, self.pad, 0, self.pad])

        for conv, w in zip(self.convs, self.ws):
            x = F.gelu(conv(x) + w(x))

        x = x[..., :-self.pad, :-self.pad]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        return self.fc2(x)

class NOMAD(nn.Module):
    """DeepONet variant with a nonlinear decoder (Seidman et al., NeurIPS 2022).

    The branch network is the same as in the DeepONet. Instead of the dot
    product with p trunk functions, a decoder network maps the branch output
    together with the query point to the solution:

        DeepONet: u(x) = sum_k b_k(kappa) t_k(x) + bias
        NOMAD:    u(x) = D(b(kappa), x)

    The output is therefore no longer restricted to the span of p fixed
    functions. With the defaults (p = 100, width 50, 5 hidden layers) and 81
    sensors, the model has 34,801 parameters, close to the 34,851 of the
    DeepONet, so a difference in accuracy cannot come from model size.

    Same interface as DeepONet:
    Branch:  (batch, n_sensors)            -> (batch, p)
    Decoder: (batch, n_points, p + 2)      -> (batch, n_points)
    """

    def __init__(self, n_sensors: int, p: int = 100,
                 branch_hidden: int = 50, decoder_hidden: int = 50,
                 n_layers: int = 5):
        super().__init__()

        self.branch = mlp(in_dim=n_sensors, hidden=branch_hidden, out_dim=p, n_layers=n_layers)
        self.decoder = mlp(in_dim=p + 2, hidden=decoder_hidden, out_dim=1, n_layers=n_layers)

    def _decode(self, b, coords):
        """b: (batch, p), coords: (batch, n_points, 2) -> (batch, n_points)."""
        n_points = coords.shape[1]
        b = b.unsqueeze(1).expand(-1, n_points, -1)  # (batch, n_points, p)
        z = torch.cat((b, coords), dim=-1)  # (batch, n_points, p + 2)
        return self.decoder(z).squeeze(-1)

    def forward(self, branch_input, coords):
        """branch_input: (batch, n_sensors), coords: (n_points, 2), shared by all fields."""
        b = self.branch(branch_input)
        coords = coords.unsqueeze(0).expand(b.shape[0], -1, -1)  # (batch, n_points, 2)
        return self._decode(b, coords)

    def forward_pointwise(self, branch_input, coords):
        """branch_input: (batch, n_sensors), coords: (batch, n_points, 2) -> (batch, n_points)."""
        b = self.branch(branch_input)
        return self._decode(b, coords)


def test_shapes():
    model = DeepONet(n_sensors=65 * 65)
    branch_in = torch.randn(8, 65 * 65)
    coords = torch.rand(256, 2)

    out = model(branch_in, coords)
    assert out.shape == (8, 256), out.shape

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} parameters")

if __name__=='__main__':
    test_shapes()

"""Custom 2D CNN feature extractor for variable-width line recognition."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.exceptions import ModelConfigError

HORIZONTAL_DOWNSAMPLE_FACTOR: int = 4
MIN_SUPPORTED_WIDTH: int = 16


def compute_cnn_output_lengths(image_widths: torch.Tensor) -> torch.Tensor:
    """Compute exact valid horizontal CNN sequence lengths ``T_i = floor(W_i / 4)``."""
    if not isinstance(image_widths, torch.Tensor):
        raise ModelConfigError(
            f"image_widths must be a torch.Tensor; got {type(image_widths).__name__}."
        )
    if image_widths.ndim != 1 or image_widths.numel() == 0:
        raise ModelConfigError(
            f"image_widths must be a non-empty 1D tensor; got shape {tuple(image_widths.shape)}."
        )
    if (image_widths < MIN_SUPPORTED_WIDTH).any():
        bad = int(image_widths.min().item())
        raise ModelConfigError(
            f"All image widths must be >= {MIN_SUPPORTED_WIDTH} so T_i >= 4; got min width {bad}."
        )
    return torch.div(image_widths, HORIZONTAL_DOWNSAMPLE_FACTOR, rounding_mode="floor").to(
        dtype=torch.long
    )


class CRNNBackboneCNN(nn.Module):
    """Five-stage 2D CNN collapsing image height to 1 while downsampling width by 4x."""

    def __init__(
        self,
        *,
        in_channels: int,
        input_height: int,
        cnn_channels: tuple[int, int, int, int],
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ModelConfigError(f"in_channels must be 1 or 3; got {in_channels!r}.")
        if input_height < 16 or input_height % 16 != 0:
            raise ModelConfigError(
                f"input_height must be >= 16 and divisible by 16; got {input_height!r}."
            )
        if len(cnn_channels) != 4 or any(c < 1 for c in cnn_channels):
            raise ModelConfigError(f"Invalid cnn_channels: {cnn_channels!r}.")

        c0, c1, c2, c3 = cnn_channels
        self.in_channels = in_channels
        self.input_height = input_height
        self.out_channels = c3
        collapse_kernel_h = input_height // 16

        # Stage 1: (B, in_channels, H, W) -> (B, c0, H/2, floor(W/2))
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        # Stage 2: (B, c0, H/2, floor(W/2)) -> (B, c1, H/4, floor(W/4))
        self.stage2 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        # Stage 3: (B, c1, H/4, floor(W/4)) -> (B, c2, H/8, floor(W/4)) via anisotropic pool (2, 1)
        self.stage3 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        # Stage 4: (B, c2, H/8, floor(W/4)) -> (B, c3, H/16, floor(W/4)) via anisotropic pool (2, 1)
        self.stage4 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        # Stage 5: (B, c3, H/16, floor(W/4)) -> (B, c3, 1, floor(W/4)) with zero horizontal shrinkage
        self.stage5_vertical_collapse = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=(collapse_kernel_h, 1), stride=(1, 1), padding=(0, 0), bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 2D feature map ``(B, C_out, 1, T_max)`` and valid widths ``(B,)``."""
        if images.ndim != 4:
            raise ModelConfigError(
                f"Expected 4D input tensor (B, C, H, W); got shape {tuple(images.shape)}."
            )
        batch_size, channels, height, max_width = images.shape
        if channels != self.in_channels:
            raise ModelConfigError(
                f"Expected {self.in_channels} input channel(s); got {channels}."
            )
        if height != self.input_height:
            raise ModelConfigError(
                f"Expected input height {self.input_height}; got {height}."
            )
        if max_width < MIN_SUPPORTED_WIDTH:
            raise ModelConfigError(
                f"Input width must be >= {MIN_SUPPORTED_WIDTH}; got {max_width}."
            )

        if image_widths is None:
            widths = torch.full(
                (batch_size,), max_width, dtype=torch.long, device=images.device
            )
        else:
            widths = image_widths.to(device=images.device, dtype=torch.long)
            if widths.shape != (batch_size,):
                raise ModelConfigError(
                    f"image_widths must have shape ({batch_size},); got {tuple(widths.shape)}."
                )
            if (widths > max_width).any():
                raise ModelConfigError(
                    f"image_widths contains value > tensor max_width ({max_width})."
                )

        output_lengths = compute_cnn_output_lengths(widths)

        x = self.stage1(images)  # (B, c0, H/2, floor(W/2))
        x = self.stage2(x)       # (B, c1, H/4, floor(W/4))
        x = self.stage3(x)       # (B, c2, H/8, floor(W/4))
        x = self.stage4(x)       # (B, c3, H/16, floor(W/4))
        x = self.stage5_vertical_collapse(x)  # (B, c3, 1, floor(W/4))
        return x, output_lengths


def _group_norm_groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class _ResidualConvBlock(nn.Module):
    """Padding-invariant GroupNorm residual block preserving spatial dimensions."""

    def __init__(self, in_ch: int, out_ch: int, *, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_group_norm_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_group_norm_groups(out_ch), out_ch)
        self.shortcut: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.GroupNorm(_group_norm_groups(out_ch), out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class CRNNResidualBackboneCNN(nn.Module):
    """GroupNorm + Residual 2D CNN preserving exact 4x horizontal downsampling ``T_i = floor(W_i / 4)``.

    Uses GroupNorm instead of BatchNorm2d so right-padding length differences in variable-width
    batches never contaminate feature statistics.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        input_height: int,
        cnn_channels: tuple[int, int, int, int],
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ModelConfigError(f"in_channels must be 1 or 3; got {in_channels!r}.")
        if input_height < 16 or input_height % 16 != 0:
            raise ModelConfigError(
                f"input_height must be >= 16 and divisible by 16; got {input_height!r}."
            )
        if len(cnn_channels) != 4 or any(c < 1 for c in cnn_channels):
            raise ModelConfigError(f"Invalid cnn_channels: {cnn_channels!r}.")

        c0, c1, c2, c3 = cnn_channels
        self.in_channels = in_channels
        self.input_height = input_height
        self.out_channels = c3
        collapse_kernel_h = input_height // 16

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_group_norm_groups(c0), c0),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        self.stage2 = nn.Sequential(
            _ResidualConvBlock(c0, c1),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        self.stage3 = nn.Sequential(
            _ResidualConvBlock(c1, c2, dropout_p=0.05),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.stage4 = nn.Sequential(
            _ResidualConvBlock(c2, c3, dropout_p=0.05),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.stage5_vertical_collapse = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=(collapse_kernel_h, 1), stride=(1, 1), padding=(0, 0), bias=False),
            nn.GroupNorm(_group_norm_groups(c3), c3),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 2D feature map ``(B, C_out, 1, T_max)`` and valid widths ``(B,)``."""
        if images.ndim != 4:
            raise ModelConfigError(
                f"Expected 4D input tensor (B, C, H, W); got shape {tuple(images.shape)}."
            )
        batch_size, channels, height, max_width = images.shape
        if channels != self.in_channels:
            raise ModelConfigError(f"Expected {self.in_channels} input channel(s); got {channels}.")
        if height != self.input_height:
            raise ModelConfigError(f"Expected input height {self.input_height}; got {height}.")
        if max_width < MIN_SUPPORTED_WIDTH:
            raise ModelConfigError(f"Input width must be >= {MIN_SUPPORTED_WIDTH}; got {max_width}.")

        if image_widths is None:
            widths = torch.full((batch_size,), max_width, dtype=torch.long, device=images.device)
        else:
            widths = image_widths.to(device=images.device, dtype=torch.long)
            if widths.shape != (batch_size,):
                raise ModelConfigError(
                    f"image_widths must have shape ({batch_size},); got {tuple(widths.shape)}."
                )
            if (widths > max_width).any():
                raise ModelConfigError(
                    f"image_widths contains value > tensor max_width ({max_width})."
                )

        output_lengths = compute_cnn_output_lengths(widths)
        x = self.stage1(images)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5_vertical_collapse(x)
        return x, output_lengths

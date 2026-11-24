import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .encoder import MiTEncoder
    from .cross_attention import CrossAttention
except ImportError:
    from encoder import MiTEncoder
    from cross_attention import CrossAttention


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels,
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CGSNet(nn.Module):
    def __init__(self, in_channels=7, num_classes=2):
        super().__init__()

        # Encoders independentes
        self.detail_encoder = MiTEncoder(in_channels)
        self.context_encoder = MiTEncoder(in_channels)

        channels = [64, 128, 320, 512]

        # Fusão entre detalhe e contexto
        self.cross_attention = nn.ModuleList([
            CrossAttention(channels=c, num_heads=4)
            for c in channels
        ])

        # Decoder
        self.decoder3 = DecoderBlock(512, 320, 256)
        self.decoder2 = DecoderBlock(256, 128, 128)
        self.decoder1 = DecoderBlock(128, 64, 64)

        self.final_conv = nn.Sequential(
            ConvBlock(64, 32),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, detail, context):
        detail_features = self.detail_encoder(detail)
        context_features = self.context_encoder(context)

        fused = [
            attention(d, c)
            for attention, d, c in zip(
                self.cross_attention,
                detail_features,
                context_features,
            )
        ]

        x = fused[3]
        x = self.decoder3(x, fused[2])
        x = self.decoder2(x, fused[1])
        x = self.decoder1(x, fused[0])

        x = self.final_conv(x)

        x = F.interpolate(
            x,
            size=detail.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return x


if __name__ == "__main__":
    model = CGSNet(in_channels=7, num_classes=2)
    model.eval()

    detail = torch.randn(1, 7, 128, 128)
    context = torch.randn(1, 7, 128, 128)

    with torch.no_grad():
        output = model(detail, context)

    parameters = sum(p.numel() for p in model.parameters())

    print("Detalhe:", tuple(detail.shape))
    print("Contexto:", tuple(context.shape))
    print("Saída:", tuple(output.shape))
    print(f"Parâmetros: {parameters:,}")

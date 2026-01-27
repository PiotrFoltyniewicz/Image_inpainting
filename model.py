import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionGate(nn.Module):
    """
    Custom spatial attention mechanism to focus on relevant features
    """
    def __init__(self, in_channels):
        super(SpatialAttentionGate, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, H, W = x.size()
        
        # Create query, key, value
        query = self.query_conv(x).view(batch_size, -1, H * W).permute(0, 2, 1)  # B x (HW) x C'
        key = self.key_conv(x).view(batch_size, -1, H * W)  # B x C' x (HW)
        value = self.value_conv(x).view(batch_size, -1, H * W)  # B x C x (HW)
        
        # Attention map
        attention = torch.bmm(query, key)  # B x (HW) x (HW)
        attention = F.softmax(attention, dim=-1)
        
        # Apply attention to value
        out = torch.bmm(value, attention.permute(0, 2, 1))  # B x C x (HW)
        out = out.view(batch_size, C, H, W)
        
        # Residual connection with learnable weight
        out = self.gamma * out + x
        return out


class ChannelAttention(nn.Module):
    """
    Channel attention to emphasize important feature channels
    """
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class ResidualAttentionBlock(nn.Module):
    """
    Residual block with dual attention (spatial + channel)
    """
    def __init__(self, channels):
        super(ResidualAttentionBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.InstanceNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.InstanceNorm2d(channels)
        self.channel_att = ChannelAttention(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.channel_att(out)
        out = out + residual
        return self.relu(out)


class Generator(nn.Module):
    """
    Generator with attention mechanisms for inpainting
    Architecture: Encoder-Decoder with skip connections and multi-scale attention
    """
    def __init__(self, input_channels=4, base_filters=64):
        super(Generator, self).__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(input_channels, base_filters, 7, padding=3),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True)
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_filters, base_filters * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 2),
            nn.ReLU(inplace=True)
        )
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_filters * 2, base_filters * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 4),
            nn.ReLU(inplace=True)
        )
        
        self.enc4 = nn.Sequential(
            nn.Conv2d(base_filters * 4, base_filters * 8, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 8),
            nn.ReLU(inplace=True)
        )
        
        # Bottleneck with attention
        self.bottleneck = nn.Sequential(
            ResidualAttentionBlock(base_filters * 8),
            SpatialAttentionGate(base_filters * 8),
            ResidualAttentionBlock(base_filters * 8),
            SpatialAttentionGate(base_filters * 8),
        )
        
        # Decoder with skip connections
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 4),
            nn.ReLU(inplace=True)
        )
        self.att_dec4 = ChannelAttention(base_filters * 8)  # After concatenation
        
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 8, base_filters * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters * 2),
            nn.ReLU(inplace=True)
        )
        self.att_dec3 = ChannelAttention(base_filters * 4)
        
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 4, base_filters, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_filters),
            nn.ReLU(inplace=True)
        )
        self.att_dec2 = ChannelAttention(base_filters * 2)
        
        # Output layer
        self.output = nn.Sequential(
            nn.Conv2d(base_filters * 2, base_filters, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters, 3, 7, padding=3),
            nn.Tanh()
        )
        
    def forward(self, x, mask):
        # Input: image + mask channel
        x_in = torch.cat([x, mask], dim=1)
        
        # Encoder
        e1 = self.enc1(x_in)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Bottleneck
        b = self.bottleneck(e4)
        
        # Decoder with attention-guided skip connections
        d4 = self.dec4(b)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.att_dec4(d4)
        
        d3 = self.dec3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.att_dec3(d3)
        
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.att_dec2(d2)
        
        # Output
        output = self.output(d2)
        
        return output


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale discriminator for better texture and structure discrimination
    """
    def __init__(self, input_channels=3):
        super(MultiScaleDiscriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, stride=2, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=stride, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)
        
        # Scale 1 (original size)
        self.scale1 = nn.Sequential(
            discriminator_block(input_channels, 64, normalize=False),
            discriminator_block(64, 128),
            discriminator_block(128, 256),
            discriminator_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1)
        )
        
        # Scale 2 (downsampled)
        self.scale2 = nn.Sequential(
            discriminator_block(input_channels, 64, normalize=False),
            discriminator_block(64, 128),
            discriminator_block(128, 256),
            nn.Conv2d(256, 1, 4, padding=1)
        )
        
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
        
    def forward(self, x):
        # Original scale
        out1 = self.scale1(x)
        
        # Downsampled scale
        x_down = self.downsample(x)
        out2 = self.scale2(x_down)
        
        return [out1, out2]


class ContrastiveProjector(nn.Module):
    """
    Projection head for contrastive learning
    Maps features to embedding space for contrastive loss
    """
    def __init__(self, in_channels, hidden_dim=256, output_dim=128):
        super(ContrastiveProjector, self).__init__()
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return F.normalize(self.layers(x), dim=1)


class FeatureExtractor(nn.Module):
    """
    Feature extractor for contrastive learning
    Extracts features from images for semantic consistency
    """
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.projector = ContrastiveProjector(512)
        
    def forward(self, x):
        features = self.features(x)
        embedding = self.projector(features)
        return features, embedding


class ARACInpaintModel(nn.Module):
    """
    Complete ARAC-Inpaint model combining all components
    """
    def __init__(self):
        super(ARACInpaintModel, self).__init__()
        self.generator = Generator()
        self.discriminator = MultiScaleDiscriminator()
        self.feature_extractor = FeatureExtractor()
        
    def forward(self, x, mask):
        # Generate inpainted image
        generated = self.generator(x, mask)
        
        # Combine masked input with generated output
        output = x * mask + generated * (1 - mask)
        
        return output, generated

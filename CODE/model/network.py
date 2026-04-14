







import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import build_backbone
from .modules import TransformerDecoder, Transformer
from einops import rearrange


class TokenEncoder(nn.Module):
    def __init__(self, channels, token_len=4, depth=1, heads=4, dim_head=64, mlp_dim=256, dropout=0.):
        super().__init__()
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels, token_len, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.transformer = Transformer(
            dim=channels,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, token_len, channels))

    def forward(self, x):
        B, C, H, W = x.shape

        # Spatial attention to create token weights
        attn_map = self.spatial_attn(x)  # [B, token_len, H, W]
        attn_map = attn_map.view(B, -1, H * W)  # [B, token_len, H*W]

        # Reshape input feature
        x_flat = x.view(B, C, H * W)  # [B, C, H*W]

        # Create tokens through einsum
        tokens = torch.einsum('bij,bkj->bik', attn_map, x_flat)  # [B, token_len, C]

        # Add positional embedding
        tokens = tokens + self.pos_embedding

        # Apply transformer
        tokens = self.transformer(tokens)

        return tokens


class TokenDecoder(nn.Module):
    def __init__(self, channels, token_len=4, depth=1, heads=4, dim_head=64, mlp_dim=256, dropout=0.):
        super().__init__()
        self.transformer_decoder = TransformerDecoder(
            dim=channels,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, channels, 4, 4))

    def forward(self, x, tokens):
        B, C, H, W = x.shape

        # Add positional embedding to feature map
        pos_emb = F.interpolate(self.pos_embedding, size=(H, W), mode='bilinear', align_corners=True)
        x = x + pos_emb

        # Reshape feature map for transformer
        x_flat = x.view(B, C, H * W).permute(0, 2, 1)  # [B, H*W, C]

        # Apply transformer decoder
        decoded = self.transformer_decoder(x_flat, tokens)

        # Reshape back to feature map
        decoded = decoded.permute(0, 2, 1).view(B, C, H, W)

        return decoded


class MSCAEnhanced(nn.Module):
    def __init__(self, channels=32, token_len=4):
        super().__init__()
        self.token_len = token_len

        # Token encoders for each scale
        self.token_encoders = nn.ModuleList([
            TokenEncoder(channels, token_len) for _ in range(3)
        ])

        # Token decoders for each scale
        self.token_decoders = nn.ModuleList([
            TokenDecoder(channels, token_len) for _ in range(3)
        ])

        # Feature alignment modules
        self.fams = nn.ModuleList([
            FAM(channels) for _ in range(2)  # For connections between different scales
        ])

    def forward(self, features):
        # features: list of 3 feature maps at different scales [s4, s8, s16]
        token_embeddings = []

        # Process each scale with token encoder
        for i, (feature, encoder) in enumerate(zip(features, self.token_encoders)):
            token_embedding = encoder(feature)
            token_embeddings.append(token_embedding)

        # Context aggregation between scales
        for i in range(len(token_embeddings) - 1, 0, -1):
            token_embeddings[i - 1] = token_embeddings[i - 1] + token_embeddings[i]

        # Decode tokens back to feature space with alignment
        decoded_features = []
        prev_feature = None

        for i, (feature, decoder, token_embedding) in enumerate(zip(features, self.token_decoders, token_embeddings)):
            decoded_feature = decoder(feature, token_embedding)

            if prev_feature is not None and i < len(self.fams) + 1:
                # Apply feature alignment
                decoded_feature = self.fams[i - 1](prev_feature, decoded_feature)

            decoded_features.append(decoded_feature)
            prev_feature = decoded_feature

        return decoded_features


class context_aggregator(nn.Module):
    def __init__(self, in_chan=32, size=32):
        super(context_aggregator, self).__init__()
        self.token_encoder = TokenEncoder(in_chan=in_chan, token_len=4)
        self.token_decoder = TokenDecoder(in_chan = 32, size = size, heads = 8)

    def forward(self, feature):
        token = self.token_encoder(feature)
        out = self.token_decoder(feature, token)
        return out

class Classifier(nn.Module):
    def __init__(self, in_chan=32, n_class=2):
        super(Classifier, self).__init__()
        self.head = nn.Sequential(
                            nn.Conv2d(in_chan * 2, in_chan, kernel_size=3, padding=1, stride=1, bias=False),
                            nn.BatchNorm2d(in_chan),
                            nn.ReLU(),
                            nn.Conv2d(in_chan, n_class, kernel_size=3, padding=1, stride=1))
    def forward(self, x):
        x = self.head(x)
        return x


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=32):
        super(ASPP, self).__init__()
        dilations = [6, 12, 18]

        # 1x1 convolution branch
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Atrous convolutions with different rates
        self.atrous_convs = nn.ModuleList()
        for dilation in dilations:
            self.atrous_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=dilation,
                          dilation=dilation, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        # Image pooling branch
        self.image_pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Output projection
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 2), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        # 1x1 branch
        res = [self.conv1(x)]

        # Atrous convolution branches
        for conv in self.atrous_convs:
            res.append(conv(x))

        # Image pooling branch
        img_level = self.image_pooling(x)
        img_level = F.interpolate(img_level, size=x.shape[2:], mode='bilinear', align_corners=True)
        res.append(img_level)

        # Concatenate and project
        return self.project(torch.cat(res, dim=1))


class FAM(nn.Module):
    def __init__(self, channels):
        super(FAM, self).__init__()
        self.flow_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, high_res, low_res):
        # Upsample low_res to match high_res size
        low_res_up = F.interpolate(low_res, size=high_res.shape[2:], mode='bilinear', align_corners=True)

        # Create flow field
        flow = self.flow_conv(torch.cat([high_res, low_res_up], dim=1))

        # Warp features
        aligned_feature = self.warp(low_res_up, flow)

        # Combine aligned features
        return high_res + aligned_feature

    def warp(self, x, flow):
        B, C, H, W = x.size()

        # Create mesh grid
        xx = torch.arange(0, W).view(1, -1).repeat(H, 1).to(x.device)
        yy = torch.arange(0, H).view(-1, 1).repeat(1, W).to(x.device)
        xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
        yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
        grid = torch.cat((xx, yy), 1).float()

        # Apply flow
        vgrid = grid + flow

        # Scale grid to [-1,1]
        vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
        vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0
        vgrid = vgrid.permute(0, 2, 3, 1)

        # Warp using grid sample
        output = F.grid_sample(x, vgrid, padding_mode='border', align_corners=True)
        return output


class CDNet(nn.Module):
    def __init__(self, backbone='resnet18', output_stride=16, img_size=512, img_chan=3, chan_num=32, n_class=2):
        super(CDNet, self).__init__()
        BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm, img_chan)

        # Add ASPP modules for each scale
        self.aspp_modules = nn.ModuleList([
            ASPP(in_channels=chan_num, out_channels=chan_num),
            ASPP(in_channels=chan_num, out_channels=chan_num),
            ASPP(in_channels=chan_num, out_channels=chan_num)
        ])

        # Replace context aggregators with enhanced MSCA module
        self.msca = MSCAEnhanced(channels=chan_num)

        self.conv_s8 = nn.Conv2d(chan_num * 2, chan_num, kernel_size=3, padding=1)
        self.conv_s4 = nn.Conv2d(chan_num * 2, chan_num, kernel_size=3, padding=1)

        self.upsamplex2 = nn.Upsample(scale_factor=2, mode="bicubic", align_corners=True)

        self.classifier1 = Classifier(n_class=n_class)
        self.classifier2 = Classifier(n_class=n_class)
        self.classifier3 = Classifier(n_class=n_class)

    def forward(self, img1, img2):
        # CNN backbone, feature extractor
        out1_s16, out1_s8, out1_s4 = self.backbone(img1)
        out2_s16, out2_s8, out2_s4 = self.backbone(img2)

        # Apply ASPP to each scale features
        out1_s16 = self.aspp_modules[0](out1_s16)
        out1_s8 = self.aspp_modules[1](out1_s8)
        out1_s4 = self.aspp_modules[2](out1_s4)

        out2_s16 = self.aspp_modules[0](out2_s16)
        out2_s8 = self.aspp_modules[1](out2_s8)
        out2_s4 = self.aspp_modules[2](out2_s4)

        # Apply enhanced MSCA to features from both time points
        msca_features1 = self.msca([out1_s4, out1_s8, out1_s16])
        msca_features2 = self.msca([out2_s4, out2_s8, out2_s16])

        # Get features at different scales after MSCA
        x1_s4, x1_s8, x1_s16 = msca_features1
        x2_s4, x2_s8, x2_s16 = msca_features2

        # First prediction (scale 16)
        x16 = torch.cat([x1_s16, x2_s16], dim=1)
        x16 = F.interpolate(x16, size=img1.shape[2:], mode='bilinear', align_corners=True)
        x16 = self.classifier1(x16)

        # Explicitly resize x1_s16 to match x1_s8's spatial dimensions
        x1_s16_up = F.interpolate(x1_s16, size=(x1_s8.shape[2], x1_s8.shape[3]), mode='bilinear', align_corners=True)
        x2_s16_up = F.interpolate(x2_s16, size=(x2_s8.shape[2], x2_s8.shape[3]), mode='bilinear', align_corners=True)

        out1_s8_fused = self.conv_s8(torch.cat([x1_s16_up, x1_s8], dim=1))
        out2_s8_fused = self.conv_s8(torch.cat([x2_s16_up, x2_s8], dim=1))

        # Second prediction (scale 8)
        x8 = torch.cat([out1_s8_fused, out2_s8_fused], dim=1)
        x8 = F.interpolate(x8, size=img1.shape[2:], mode='bilinear', align_corners=True)
        x8 = self.classifier2(x8)

        # Explicitly resize out1_s8_fused to match x1_s4's spatial dimensions
        out1_s8_up = F.interpolate(out1_s8_fused, size=(x1_s4.shape[2], x1_s4.shape[3]), mode='bilinear',
                                   align_corners=True)
        out2_s8_up = F.interpolate(out2_s8_fused, size=(x2_s4.shape[2], x2_s4.shape[3]), mode='bilinear',
                                   align_corners=True)

        out1_s4_fused = self.conv_s4(torch.cat([out1_s8_up, x1_s4], dim=1))
        out2_s4_fused = self.conv_s4(torch.cat([out2_s8_up, x2_s4], dim=1))

        # Third prediction (scale 4)
        x = torch.cat([out1_s4_fused, out2_s4_fused], dim=1)
        x = F.interpolate(x, size=img1.shape[2:], mode='bilinear', align_corners=True)
        x = self.classifier3(x)

        return x, x8, x16

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


# class CDNet(nn.Module):
#     def __init__(self,  backbone='resnet18', output_stride=16, img_size = 512, img_chan=3, chan_num = 32, n_class =2):
#         super(CDNet, self).__init__()
#         BatchNorm = nn.BatchNorm2d
#
#         self.backbone = build_backbone(backbone, output_stride, BatchNorm, img_chan)
#         self.w_top_down = nn.Parameter(torch.ones(2, 2))  # 每个节点2个输入，共2个节点
#         self.w_bottom_up = nn.Parameter(torch.ones(2, 3))  # 每个节点3个输入，共3个节点
#         self.CA_s16 = context_aggregator(in_chan=chan_num, size=img_size//16)
#         self.CA_s8 = context_aggregator(in_chan=chan_num, size=img_size//8)
#         self.CA_s4 = context_aggregator(in_chan=chan_num, size=img_size//4)
#
#         self.conv_s8 = nn.Conv2d(chan_num*2, chan_num, kernel_size=3, padding=1)
#         self.conv_s4 = nn.Conv2d(chan_num*2, chan_num, kernel_size=3, padding=1)
#
#         self.upsamplex2 = nn.Upsample(scale_factor=2, mode="bicubic", align_corners=True)  # 上采样算法
#
#         self.classifier1 = Classifier(n_class = n_class)
#         self.classifier2 = Classifier(n_class = n_class)
#         self.classifier3 = Classifier(n_class = n_class)
#
#
#     def forward(self, img1, img2):
#         # CNN backbone, feature extractor
#         out1_s16, out1_s8, out1_s4 = self.backbone(img1)  # 特征提取后
#         out2_s16, out2_s8, out2_s4 = self.backbone(img2)
#
#         # context aggregate (scale 16, scale 8, scale 4)
#         x1_s16 = self.CA_s16(out1_s16)
#         x2_s16 = self.CA_s16(out2_s16)
#         w = F.softmax(self.w_top_down[0], dim=0)
#         x1_s16_up = self.upsamplex2(x1_s16)
#         out1_s8_td = w[0] * out1_s8 + w[1] * x1_s16_up
#         x2_s16_up = self.upsamplex2(x2_s16)
#         out2_s8_td = w[0] * out2_s8 + w[1] * x2_s16_up
#         x1_s8 = self.CA_s8(out1_s8_td)
#         x2_s8 = self.CA_s8(out2_s8_td)
#         w = F.softmax(self.w_top_down[1], dim=0)
#         x1_s8_up = self.upsamplex2(x1_s8)
#         out1_s4_td = w[0] * out1_s4 + w[1] * x1_s8_up
#         x2_s8_up = self.upsamplex2(x2_s8)
#         out2_s4_td = w[0] * out2_s4 + w[1] * x2_s8_up
#         x1_s4 = self.CA_s4(out1_s4_td)
#         x2_s4 = self.CA_s4(out2_s4_td)
#
#         # w = F.softmax(self.w_bottom_up[0], dim=0)
#         # x1_s4_end = w[0] * out1_s4 + w[1] * x1_s4+w[2] * x1_s4
#         # x2_s4_end = w[0] * out2_s4 + w[1] * x2_s4+w[2] * x2_s4
#         x = torch.cat([x1_s4, x2_s4], dim=1)
#         x = F.interpolate(x, size=img1.shape[2:], mode='bicubic', align_corners=True)
#         x = self.classifier3(x)
#
#         w = F.softmax(self.w_bottom_up[0], dim=0)
#         x1_s8_down = F.max_pool2d(x1_s4, kernel_size=2)
#         x1_s8_end = w[0] * out1_s8 + w[1] * x1_s8 + w[2] * x1_s8_down
#         x2_s8_down = F.max_pool2d(x2_s4, kernel_size=2)
#         x2_s8_end = w[0] * out2_s8 + w[1] * x2_s8 + w[2] * x2_s8_down
#         x8 = torch.cat([x1_s8_end, x2_s8_end], dim=1)
#         x8 = F.interpolate(x8, size=img1.shape[2:], mode='bicubic', align_corners=True)
#         x8 = self.classifier2(x8)
#
#         w = F.softmax(self.w_bottom_up[1], dim=0)
#         x1_s16_down = F.max_pool2d(x1_s8_end, kernel_size=2)
#         x1_s16_end = w[0] * out1_s16 + w[1] * out1_s16 + w[2] * x1_s16_down
#         x2_s16_down = F.max_pool2d(x2_s8_end, kernel_size=2)
#         x2_s16_end = w[0] * out2_s16 + w[1] * out2_s16 + w[2] * x2_s16_down
#         x16 = torch.cat([x1_s16_end, x2_s16_end], dim=1)
#         x16 = F.interpolate(x16, size=img1.shape[2:], mode='bicubic', align_corners=True)
#         x16 = self.classifier1(x16)
#
#         return x, x8, x16
#
#     def freeze_bn(self):
#         for m in self.modules():
#             if isinstance(m, nn.BatchNorm2d):
#                 m.eval()


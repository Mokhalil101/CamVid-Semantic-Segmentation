"""Architectures copied unchanged from UNet_Segmentation_Pytorch.ipynb. Config values come from the notebook."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

IMG_H, IMG_W = 384, 512
NUM_CLASSES = 11
CLASS_NAMES = ["Sky","Building","Pole","Road","Pavement","Tree","SignSymbol","Fence","Car","Pedestrian","Bicyclist"]
PALETTE = np.array([(128,128,128),(128,0,0),(192,192,128),(128,64,128),(60,40,222),(128,128,0),
                    (192,128,128),(64,64,128),(64,0,128),(64,64,0),(0,128,192)], dtype=np.uint8)
MEAN = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
STD = torch.tensor([0.229,0.224,0.225]).view(3,1,1)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch,out_ch,3,padding=1,bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.conv(x)

class EncoderDecoder(nn.Module):
    def __init__(self, in_ch=3, num_classes=NUM_CLASSES, base=32):
        super().__init__()
        c = [base, base*2, base*4, base*8]
        self.enc1=ConvBlock(in_ch,c[0]); self.enc2=ConvBlock(c[0],c[1]); self.enc3=ConvBlock(c[1],c[2]); self.enc4=ConvBlock(c[2],c[3])
        self.pool=nn.MaxPool2d(2)
        self.bottleneck=ConvBlock(c[3],c[3]*2)
        self.up4=nn.ConvTranspose2d(c[3]*2,c[3],2,stride=2); self.dec4=ConvBlock(c[3],c[3])
        self.up3=nn.ConvTranspose2d(c[3],c[2],2,stride=2); self.dec3=ConvBlock(c[2],c[2])
        self.up2=nn.ConvTranspose2d(c[2],c[1],2,stride=2); self.dec2=ConvBlock(c[1],c[1])
        self.up1=nn.ConvTranspose2d(c[1],c[0],2,stride=2); self.dec1=ConvBlock(c[0],c[0])
        self.head=nn.Conv2d(c[0],num_classes,1)
    def forward(self, x):
        x=self.pool(self.enc1(x)); x=self.pool(self.enc2(x)); x=self.pool(self.enc3(x)); x=self.pool(self.enc4(x))
        x=self.bottleneck(x)
        x=self.dec4(self.up4(x)); x=self.dec3(self.up3(x)); x=self.dec2(self.up2(x)); x=self.dec1(self.up1(x))
        return self.head(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.op=nn.Sequential(nn.MaxPool2d(2), ConvBlock(in_ch,out_ch))
    def forward(self, x): return self.op(x)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__(); self.up=nn.ConvTranspose2d(in_ch,out_ch,2,stride=2); self.conv=ConvBlock(out_ch+skip_ch,out_ch)
    def forward(self, x, skip):
        x=self.up(x)
        if x.shape[-2:]!=skip.shape[-2:]: x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
        return self.conv(torch.cat([skip,x],dim=1))

class UNet(nn.Module):
    def __init__(self, in_ch=3, num_classes=NUM_CLASSES, base=32):
        super().__init__()
        c=[base,base*2,base*4,base*8,base*16]
        self.inc=ConvBlock(in_ch,c[0]); self.down1=Down(c[0],c[1]); self.down2=Down(c[1],c[2]); self.down3=Down(c[2],c[3]); self.down4=Down(c[3],c[4])
        self.up1=Up(c[4],c[3],c[3]); self.up2=Up(c[3],c[2],c[2]); self.up3=Up(c[2],c[1],c[1]); self.up4=Up(c[1],c[0],c[0])
        self.head=nn.Conv2d(c[0],num_classes,1)
    def forward(self, x, return_features=False):
        x1=self.inc(x); x2=self.down1(x1); x3=self.down2(x2); x4=self.down3(x3); x5=self.down4(x4)
        d=self.up1(x5,x4); d=self.up2(d,x3); d=self.up3(d,x2); d=self.up4(d,x1)
        out=self.head(d)
        return (out,[x1,x2,x3,x4,x5]) if return_features else out

# id -> (display name, class, checkpoint file written by the notebook's final cell)
REGISTRY = {
    "unet": ("U-Net", UNet, "unet_baseline.pth"),
    "encoder_decoder": ("Encoder-Decoder", EncoderDecoder, "encoder_decoder_baseline.pth"),
}

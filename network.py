import torch
import torch.nn as nn

def conv_layer(input, output, stride=2, kernel_size=(3, 3), padding=1):
    return nn.Sequential(
        nn.Conv2d(input, output, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.PReLU(),
        nn.Dropout() # could make inplace true, which OG paper does, but seems weird.
    )

class DPCNet(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO OG code uses one CNN, but paper implies 2 distinct CNNs here. Must decide which
        self.cnn = nn.Sequential(
                    conv_layer(6, 64, 2),
                    conv_layer(64, 64, 2),
                    conv_layer(64, 128, 1),
                )
        
        # self.cnn2 = nn.Sequential(
        #             conv_layer(6, 64, 2),
        #             conv_layer(64, 64, 2),
        #             conv_layer(64, 128, 1),
        #         )
        
        self.cnn_out = nn.Sequential(
                       conv_layer(256, 256),
                       conv_layer(256, 512),
                       conv_layer(512, 1024),
                       conv_layer(1024, 4096),
                       conv_layer(4096, 4096),
                       conv_layer(4096, 6),
                       nn.Conv2d(6, 6, kernel_size=(1, 2), stride=2, padding=0)
                       )
        nn.init.zeros_(self.cnn_out[-1].weight)
        nn.init.zeros_(self.cnn_out[-1].bias)
        
        
    def forward(self, img_1, img_2):
        x = self.cnn(img_1)
        x2 = self.cnn(img_2)
        
        x = torch.concat((x, x2), 1)
        
        y = self.cnn_out(x)
        return y.reshape((-1, 6))
        
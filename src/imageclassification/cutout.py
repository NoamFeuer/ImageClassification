import torch

class Cutout:
    def __init__(self, length=8):
        self.length = length

    def __call__(self, img): # img shape [C, H, W]
        _, h, w = img.shape

        x = torch.randint(w, (1,)).item()
        y = torch.randint(h, (1,)).item()

        x1, x2 = max(0, x - self.length // 2), min(w, x + self.length // 2)
        y1, y2 = max(0, y - self.length // 2), min(h, y + self.length // 2)

        img[:, y1:y2, x1:x2] = 0.0 # 0 = neutral gray after Normalize(0.5, 0.5)

        return img

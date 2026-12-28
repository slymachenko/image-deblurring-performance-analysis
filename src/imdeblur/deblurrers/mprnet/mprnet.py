import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
from collections import OrderedDict

from .Deblurring.MPRNet import MPRNet
from imdeblur.deblurrers.deblurrer import Deblurrer


class MPRNetDeblurrer(Deblurrer):
    tile_size = 1024
    tile_overlap = 128
    img_mul_of = 8

    def __init__(self, weights_path: str):
        super().__init__(name="mprnet")

        # Initialize the model
        self.model = MPRNet()
        self.model.cuda()

        self._load_checkpoint(self.model, weights_path)
        # self.model.eval()
        self.model.train(True).half()

    def deblur(self, image: np.ndarray) -> np.ndarray:
        # The weights expect RGB, the interface takes BGR
        input_ = TF.to_tensor(image[:, :, ::-1].copy())
        h, w = input_.shape[1:]
        padded_height = ((h + self.img_mul_of - 1) // self.img_mul_of) * self.img_mul_of
        padded_width = ((w + self.img_mul_of - 1) // self.img_mul_of) * self.img_mul_of
        input_ = F.pad(
            input_,
            (0, padded_width - w, 0, padded_height - h),
            "reflect",
        )

        if max(padded_height, padded_width) > self.tile_size:
            restored = self._predict_tiled(input_)
        else:
            restored = self._predict(input_)
        torch.cuda.empty_cache()

        restored = np.clip(restored[:h, :w, :], 0, 1)
        restored = (restored * 255).round().astype(np.uint8)
        return restored[:, :, ::-1].copy()

    def _predict(self, image: torch.Tensor) -> np.ndarray:
        input_ = image.unsqueeze(0).cuda().half()

        with torch.inference_mode():
            restored = self.model(input_)[0][0].float().cpu().numpy()

        return np.transpose(restored, (1, 2, 0))

    def _predict_tiled(self, image: torch.Tensor) -> np.ndarray:
        _, height, width = image.shape
        y_starts = self._tile_starts(height)
        x_starts = self._tile_starts(width)
        result = np.zeros((height, width, 3), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)

        for y_index, y_start in enumerate(y_starts):
            y_end = min(y_start + self.tile_size, height)
            y_weights = self._axis_weights(y_starts, y_index, height)
            for x_index, x_start in enumerate(x_starts):
                x_end = min(x_start + self.tile_size, width)
                x_weights = self._axis_weights(x_starts, x_index, width)
                weights = np.outer(y_weights, x_weights)
                tile = self._predict(image[:, y_start:y_end, x_start:x_end])

                result[y_start:y_end, x_start:x_end] += tile * weights[:, :, None]
                weight_sum[y_start:y_end, x_start:x_end] += weights

        return result / weight_sum[:, :, None]

    def _tile_starts(self, length: int) -> list[int]:
        if length <= self.tile_size:
            return [0]

        step = self.tile_size - self.tile_overlap
        last_start = length - self.tile_size
        tile_count = (last_start + step - 1) // step + 1
        starts = [
            round(index * last_start / (tile_count - 1) / self.img_mul_of)
            * self.img_mul_of
            for index in range(tile_count)
        ]
        starts[-1] = last_start
        return list(dict.fromkeys(starts))

    def _axis_weights(self, starts: list[int], index: int, length: int) -> np.ndarray:
        start = starts[index]
        end = min(start + self.tile_size, length)
        weights = np.ones(end - start, dtype=np.float32)

        if index > 0:
            overlap = min(starts[index - 1] + self.tile_size, length) - start
            ramp = np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)
            weights[:overlap] = np.minimum(weights[:overlap], ramp)

        if index + 1 < len(starts):
            overlap = end - starts[index + 1]
            ramp = np.arange(overlap, 0, -1, dtype=np.float32) / (overlap + 1)
            weights[-overlap:] = np.minimum(weights[-overlap:], ramp)

        return weights

    def _load_checkpoint(self, model, weights_path):
        checkpoint = torch.load(weights_path)
        try:
            model.load_state_dict(checkpoint["state_dict"])
        except:
            state_dict = checkpoint["state_dict"]
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k[7:]  # remove `module.`
                new_state_dict[name] = v
            model.load_state_dict(new_state_dict)

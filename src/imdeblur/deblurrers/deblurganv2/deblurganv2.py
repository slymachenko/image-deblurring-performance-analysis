import torch
import torch.nn as nn
import numpy as np
import cv2
import albumentations as albu
import functools

from .fpn_inception import FPNInception
from imdeblur.deblurrers.deblurrer import Deblurrer


class DeblurGANv2Deblurrer(Deblurrer):
    tile_size = 2048
    tile_overlap = 128
    block_size = 32

    def __init__(self, weights_path: str):
        super().__init__(name="deblurganv2")

        # Define normalization layer for instance normalization
        def get_norm_layer(norm_type="instance"):
            if norm_type == "instance":
                return functools.partial(
                    nn.InstanceNorm2d, affine=False, track_running_stats=True
                )
            else:
                raise NotImplementedError(
                    "normalization layer [%s] is not found" % norm_type
                )

        # Initialize the model
        self.model = nn.DataParallel(
            FPNInception(norm_layer=get_norm_layer(norm_type="instance"))
        ).cuda()
        self.model.load_state_dict(torch.load(weights_path)["model"])
        self.model.train(True)  # Keep in train mode for norm layer stats

        # Define normalization function
        self.normalize = albu.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def deblur(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape

        # Preprocess: the weights expect RGB, the interface takes BGR
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Normalize and pad the image to the model's required block size
        image = self.normalize(image=image)["image"]
        min_height = ((h + self.block_size - 1) // self.block_size) * self.block_size
        min_width = ((w + self.block_size - 1) // self.block_size) * self.block_size
        image_padded = np.pad(
            image,
            ((0, min_height - h), (0, min_width - w), (0, 0)),
            mode="constant",
            constant_values=0,
        )

        if max(min_height, min_width) > self.tile_size:
            pred = self._predict_tiled(image_padded)
        else:
            pred = self._predict(image_padded)
        torch.cuda.empty_cache()

        # Postprocess: Convert back to image format and remove padding
        pred = (pred + 1) / 2.0 * 255.0  # Rescale from [-1,1] to [0,255]
        pred = pred.astype("uint8")
        pred = pred[:h, :w, :]  # Remove padding
        pred = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)

        return pred

    def _predict(self, image: np.ndarray) -> np.ndarray:
        x = np.transpose(image, (2, 0, 1))  # HWC to CHW
        x = np.expand_dims(x, 0)  # Add batch dimension
        x = torch.from_numpy(x).float().cuda()

        with torch.inference_mode():
            pred = self.model(x)[0].float().cpu().numpy()

        return np.transpose(pred, (1, 2, 0))  # CHW to HWC

    def _predict_tiled(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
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
                tile = self._predict(image[y_start:y_end, x_start:x_end])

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
            round(index * last_start / (tile_count - 1) / self.block_size)
            * self.block_size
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

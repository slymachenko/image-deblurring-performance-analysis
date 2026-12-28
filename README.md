# image-deblurring-performance-analysis

**Name:** Statistical Analysis of Image Deblurring Methods Performance Across Classical and AI-Based Approaches  

In the field of image processing, the degradation of image quality due to various types of distorions poses significant challenges for both human interpretation and machine learning applications. This project aims to systematically investigate blur image distortions by statistically analyzing relationships between parameters of the blurred images and metrics of the deblurring methods, both classical and AI-based.

Dataset is availiable on [[HuggingFace]](https://huggingface.co/datasets/slymachenko/image-deblurring-performance-analysis)

## Getting Started

Use Python 3.10-3.13 and install the project from the repository root.

For dataset analysis:

```bash
python -m pip install -e .
```

For dataset creation on a CUDA 12.4-compatible NVIDIA system, install the PyTorch CUDA wheels, then the optional creation dependencies. `img2dataset` requires `albumentations<2`, so the `dev` extra constrains Albumentations to the compatible 1.x series.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
python -m pip install -e ".[dev]"
```

Download the dataset from [[HuggingFace](https://huggingface.co/datasets/slymachenko/image-deblurring-performance-analysis)] and follow its file structure under `data/image-deblurring-performance-analysis/`. Then run the desired notebook from the repository.

## Credits

Parts of this project were inspired by or copied from the following sources:

- [HQ-50K Dataset](https://github.com/littleyaang/hq-50k)
- [MPRNet repository](https://github.com/swz30/MPRNet)
- [DeblurGAN-v2 repository](https://github.com/VITA-Group/DeblurGANv2)

## License

The project is released under the [MIT license](LICENSE).

# napari-sprout

The napari plugin of [SPROUT](https://github.com/EchanHe/SPROUT): multi-part segmentation of 2D and 3D greyscale images (e.g. CT, MRI) without training data.

- **Seeds**: thresholds and erosion split an image into parts; adaptive seed and sweep adaptive seed combine several settings ([which one?](https://github.com/EchanHe/SPROUT/blob/main/docs/config_sweep_adaptive_seed.md#which-adaptive-seed-should-i-use)).
- **Grow**: seeds grow back to the full shape of each part.
- **Edit**: split, merge, relabel and clean regions.
- **Prompt (AI)**: seeds as prompts for nnInteractive.
- **ROI & Boundary**: work inside a region; make boundary masks.

## Install

```bash
pip install "napari-sprout[all]"     # with napari and Qt
pip install napari-sprout            # napari already installed
```

For the Prompt (AI) tab also run `pip install "sprout-seg[ai]"` (with an NVIDIA GPU, install PyTorch for your CUDA version first), then `nninteractive-download-model` for the model weights (about 400 MB; CC BY-NC-SA 4.0, non-commercial).

## Use

Start napari and open **Plugins → SPROUT**. Videos: [SPROUT playlist](https://www.youtube.com/watch?v=4DHI1gs1lzc&list=PL8tsvVKJ9n6FjYYplo-IAwKBLxDh578aj). Docs and the command line (`sprout`): [github.com/EchanHe/SPROUT](https://github.com/EchanHe/SPROUT).

## Cite

Y. He, M. Camaiti, L.E. Roberts, J.M. Mulqueeney, E. Ioannou, M. Didziokas, A. Goswami. *SPROUT: a user-friendly and scalable toolkit for multi-class segmentation of volumetric images.* Nature Communications (2026). [doi:10.1038/s41467-026-80285-2](https://doi.org/10.1038/s41467-026-80285-2)

MIT License.

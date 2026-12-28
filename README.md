# 🖼️ Panoptic Segmentation

**A panoptic segmentation pipeline that combines Mask R-CNN and DeepLabV3 to label every pixel of a scene.**

![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

Academic project, Master's in Intelligent Systems, Sorbonne Université (2025-2026). It follows the idea of [Kirillov et al., CVPR 2019](https://arxiv.org/abs/1801.00868): separate countable objects ("things") from surfaces ("stuff"), then merge both into one map.

## Pipeline

```mermaid
flowchart LR
    IMG[Image] --> M[Mask R-CNN<br/>object masks]
    IMG --> D[DeepLabV3 ResNet-101<br/>class of each pixel]
    M --> F[Fusion<br/>objects take priority]
    D --> F
    F --> OUT[Panoptic image]
```

| | Version 1 (`main.py`) | Version 2 (`main_v2.py`) |
|---|---|---|
| Objects | Mask R-CNN Inception v2, OpenCV DNN | Same |
| Surfaces | DeepLabV3 exported to ONNX | DeepLabV3 run directly in PyTorch, GPU if available |
| Overlay | Fixed | Different opacity for objects and surfaces |

Both versions use pre-trained weights. No model was trained for this project.

## Run it

```bash
git clone https://github.com/AhmedWalidbou/panoptic-segmentation.git
cd panoptic-segmentation
pip install -r requirements.txt
mkdir dnn
```

Put these two Mask R-CNN files in `dnn/` (model `mask_rcnn_inception_v2_coco_2018_01_28` from the TensorFlow model zoo, and its OpenCV configuration):

- `frozen_inference_graph_coco.pb`
- `mask_rcnn_inception_v2_coco_2018_01_28.pbtxt`

**Version 1**

```bash
python src/export_deeplab_cityscapes.py
python src/main.py
```

**Version 2** reads its images from an `images/` folder at the root, so copy the samples there first:

```bash
python -c "import shutil; shutil.copytree('data/images', 'images', dirs_exist_ok=True)"
python src/main_v2.py
```

Results are written to `results/` and `results_v2/`.

## Evaluation status

The pipeline has been checked visually on four sample images: a street crowd, a living room, a park and an urban scene. **It has not been evaluated on an annotated dataset.**

- The score printed by the scripts is the overlap between the object map and the surface map. It is not the Panoptic Quality metric of the paper, which requires ground-truth annotations.
- `src/compare_pq.py` plots illustrative values, not measurements.

## Known limits

- Despite its name, the exported "Cityscapes" model uses COCO weights with VOC labels.
- Version 2 does not normalise images before DeepLabV3, which probably reduces its quality.
- The fusion loops over pixels in Python, so it is slow on large images.

## Next steps

1. Measure the real Panoptic Quality on COCO or Cityscapes annotations.
2. Normalise the inputs and vectorise the fusion.
3. Compare with an end-to-end model such as Mask2Former.

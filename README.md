# LIDAR_Seg_SqueezeSeg

**PAI-SG Phase 11 `SqueezeSeg` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SqueezeSeg | `perception.segmentation` | supervised | from_scratch, S budget | pass | 0.460 | 5 / 5 |

## Method

Range-image segmentation with Fire modules and a recurrent bilateral CRF; labels come from the 3D boxes. Minimum = predicting 'car' everywhere + 0.05.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wu et al., SqueezeSeg: Convolutional neural nets with recurrent CRF for real-time road-object segmentation from 3D LiDAR point cloud, ICRA 2018

## Results

Data: KITTI Object, first 3,000 training frames: 64x512 front-view range images; every 5th frame is test.

Value: mean IoU of car, pedestrian, cyclist.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `li_squeezeseg` | 0.460 | 0.015 | 0.065 | 0.287 -> 0.089 | pass |
| 778 | `li_squeezeseg_s778` | 0.472 | 0.015 | 0.065 | 0.284 -> 0.087 | pass |
| 779 | `li_squeezeseg_s779` | 0.455 | 0.015 | 0.065 | 0.280 -> 0.091 | pass |
| 780 | `li_squeezeseg_s780` | 0.447 | 0.015 | 0.065 | 0.301 -> 0.094 | pass |
| 781 | `li_squeezeseg_s781` | 0.477 | 0.015 | 0.065 | 0.285 -> 0.086 | pass |

All 5 finished seeds: mean 0.462, range 0.447 - 0.477 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 603268 |
| n_train | 2400 |
| n_test | 600 |
| frames | 3000 |
| class_counts | None |
| confusion | [[13698029, 269207, 58639, 17622], [22227, 655887, 411, 784], [5274, 413, 47441, 3637], [2921, 252, 6178, 13511]] |
| train_min | 16.4 |
| iou_car | 0.691 |
| iou_ped | 0.3889 |
| iou_cyc | 0.3009 |
| peak_vram_gb | 2.65 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `li_squeezeseg_model.pth` (2.5 MB), SHA-256 `b227927102a3757aed9f1f37e3ac3568d3dc2668a034ec168204dd08c7215df1`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_lidar.py --model squeezeseg --name li_squeezeseg
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.

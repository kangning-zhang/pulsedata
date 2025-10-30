from pathlib import Path
import sys
import copy

import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from importlib import reload

from pulsepytools.utilities.image import rescale_np, overlay_heatmap
import usgazenet.train
usgazenet.train = reload(usgazenet.train)
from usgazenet.salretrain import SalReTrainer

import os
os.environ['LOCAL_DATA_DIR']='~/DiskSSD/Datasets/PULSE/Cached_data_sal/'

base_path = Path('/home/engs2041/Documents/US-GazeNet/train_dir/salretrain')


model_folders_dict = {
    'sononet': [
        '2019-10-10_13:16_sononet_dil_pretrained_last_128_xVal0',
    ],
    'rand': [
        # '2019-10-09_21:28_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal0',
        '2019-10-10_00:39_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal0',
    ],
}


path = copy.deepcopy(sys.path)


def reset_path():
    sys.path = path


sys.path.append('/home/engs2041/Documents/US-GazeNet')

x_val_step = 0
model_idx = 0
model_list = ['rand', 'sononet']

# trainers, datasets = [], []
# for model in model_list:
#     model_path = base_path / model_folders_dict[model][x_val_step]
#     train = SalReTrainer(
#         salretrain_dir=model_path, saliency=True, temporal=False,
#         x_val_step=x_val_step)
#     _ = train.model
#     train.set_datasets(phases=('val',))
#     datasets.append(train.datasets['val'])
#     trainers.append(train)
#
#
# for train in trainers:
#     del train.datasets['train']

indices = [294, 43]
# indices = None
n_samples = 20
# seed = 27
seed = 2022

if indices is not None:
    n_samples = len(indices)

# fig, ax = plt.subplots(n_samples, 5, figsize=(18.5,12))
fig, ax = plt.subplots(
    n_samples, 2 + len(model_list),
    figsize=(8 + 3.5 * len(model_list), 3 * n_samples))
fig.patch.set_alpha(0.)
plt.tight_layout(pad=0, h_pad=0.00, w_pad=0.00)

for ax_ in ax:
    for ax__ in ax_:
        ax__.axis('off')
        pass
plt.subplots_adjust(wspace=0.015, hspace=0.01)

size = None
dataset = None, None
for model_idx, model in enumerate(model_list):
    saliency = False
    model_path = base_path / 'saliency' / model_folders_dict[model][x_val_step]
    train = SalReTrainer(
        salretrain_dir=model_path, saliency=True,
        x_val_step=x_val_step, num_workers=0,
        in_channels=1 if model in ('rand', 'sononet') else 4)
    _ = train.model

    if model_idx == 0:
        train.set_datasets(phases=('val',))
        dataset = train.datasets['val']

    if indices is None:
        np.random.seed(seed)
        indices = np.random.choice(len(dataset), n_samples, replace=False)
        print(list(zip(range(n_samples), indices)))

    for im_idx, idx in enumerate(indices):
        frame, smap, points, salmap, point = dataset[idx]
        if size is None:
            size = frame.shape[1:3]

        batch = np.reshape(frame, [1, 1] + list(frame.shape[1:3]))
        batch = torch.from_numpy(batch).float().requires_grad_(False).to(
            train.device)
        if train.in_channels > 1:
            batch = batch.expand(-1, train.in_channels, -1, -1)
        output = train.model(batch)
        output = train.to_numpy(output)

        frame = np.uint8(255. * rescale_np(frame[0, :, :]))
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if train.saliency:
            output = output[0, 0, :, :]
            output = np.exp(output)
            # TODO: Check if sums to 1
            print(np.sum(output))
            output = rescale_np(output)
            pred_map = cv2.resize(output, size[::-1])
            salmap = rescale_np(salmap)

            overlay_pred = overlay_heatmap(frame, pred_map, alpha=0.5,#0.7
                                           alpa_power=0,colormap='gist_heat')

            if model_idx == 0:
                overlay_gt = overlay_heatmap(frame, salmap, alpha=0.5, alpa_power=0,colormap='gist_heat')
                ax[im_idx, 0].imshow(frame)
                ax[im_idx, 0].set_ylabel(str(idx))
                ax[im_idx, 1].imshow(overlay_gt)

            ax[im_idx, 2 + model_idx].imshow(overlay_pred)

        else:
            output = output[0, :]
            pred_point = frame.copy()
            pred_point = cv2.drawMarker(
                pred_point, tuple(output.astype(np.uint8)),
                (255, 140, 140), cv2.MARKER_CROSS, 21, 2)

            gaze_points = frame.copy()
            for this_point in points:
                gaze_points = cv2.drawMarker(
                    gaze_points, tuple(this_point.astype(np.uint8)),
                    (80, 255, 140), cv2.MARKER_CROSS, 21, 2)

            ax[im_idx, 3].imshow(gaze_points)
            ax[im_idx, 4].imshow(pred_point)

results_path = Path('./train_dir/output_sal')
plt.savefig(results_path / f'examples_ns_{n_samples}-samples_seed-{seed}.svg')
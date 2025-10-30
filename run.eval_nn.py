
import torch
from usgazenet.retrain import ReTrainer
import matplotlib.pyplot as plt
from pulsepytools.utilities.image import rescale_np
import numpy as np
import cv2
import matplotlib.gridspec as gridspec
import math


# model_dir = "saliency/2018-11-17_22:22_se_resnext50_16x4d_usgn_64_dil_xVal0"
# model_dir = "gaze/2018-11-17_22:49_se_resnext50_16x4d_usgn_64_gaze_xVal0"

# model_dir = "saliency/2018-11-22_14:42_se_resnext50_16x4d_usgn_64_dil_xVal0"
# model_dir = "saliency/2018-11-22_20:06_se_resnext50_16x4d_usgn_64_dil_xVal1"
# model_dir = "saliency/2018-11-22_14:47_se_resnext50_16x4d_usgn_64_dil_xVal2"

sal_dir = "saliency/2018-11-23_15:48_se_resnext50_16x4d_usgn_64_dil_xVal2"
# x_val = 2

# model_dir = "saliency/2018-11-26_10:26_vgg16_xVal2"

# model_dir = "gaze/2018-11-22_14:44_se_resnext50_16x4d_usgn_64_gaze_xVal0"
# model_dir = "gaze/2018-11-22_22:16_se_resnext50_16x4d_usgn_64_gaze_xVal1"
gaze_dir = "gaze/2018-11-22_17:07_se_resnext50_16x4d_usgn_64_gaze_xVal2"
x_val = 2

# model_dir = "/local/ball4916/train/US-GazeNet/current/" + model_dir
model_dir = "/local/ball4916/train/US-GazeNet/current/"

# indices = [258, 375, 63, 314, 145]
# indices = [138, 342, 63, 106, 375, 345, 28, 191, 258, 158]
indices = [138, 63, 106, 375, 28]
# indices = None
n_samples = 16
seed = 227

trainers = [
    ReTrainer(model_name='sononet', fine_tune='last', num_workers=4, load_weights=True, x_val_step=x_val),
    ReTrainer(model_dir=model_dir + sal_dir, num_workers=4, fine_tune='last', load_weights=True, x_val_step=x_val),
    ReTrainer(model_dir=model_dir + gaze_dir, num_workers=4, fine_tune='last', load_weights=True, x_val_step=x_val),
    ReTrainer(model_dir=model_dir + sal_dir, num_workers=4, fine_tune='last', load_weights=False, x_val_step=x_val),
]

n_models = len(trainers)

to_numpy = trainers[-1].to_numpy
trainers[-1].set_datasets(phases=('val',))
dataset = trainers[-1].datasets['val']
label_mapping = dataset.label_mapping

nn_results = []
for m in range(n_models):
    trainer = trainers.pop(0)
    # nearest_neighbours, indices, query_classes
    nn_results += [trainer.query_features(indices=indices, n_samples=n_samples, seed=seed, plot_n_neighbours=0)]
    del trainer
    torch.cuda.empty_cache()

indices = nn_results[0][1]
n_nn = 2

fig = plt.figure(figsize=(2.5 * (1 + n_nn * n_models), 2.1 * len(indices)))
# fig, ax = plt.subplots(len(indices), 1 + n_nn * n_models,
#                        figsize=(1.6 * (1 + n_nn * n_models),
#                                 1.5 * len(indices)))

gs1 = gridspec.GridSpec(len(indices), 1 + n_nn * n_models + 4,
                        wspace=0.02, hspace=0.01,
                        width_ratios=[1, 0.04, 1, 1, 0.04, 1, 1, 0.04, 1, 1, 0.04, 1, 1],
                        left=0.01, right=0.99, bottom=0.01, top=0.99)
# gs1.update(wspace=0.1)
# gs2 = gridspec.GridSpec(len(indices), 1 + n_nn * n_models,)
# gs2.update(wspace=0.01)
ax = []
for i in range(len(indices)):
    ax.append([])
    for j in range( 1 + n_nn * n_models):
        j_idx = j + int((j + 1) // 2)
        ax[-1].append(plt.subplot(gs1[i,j_idx], ))

for ax_ in ax:
    for ax__ in ax_:
        # continue
        ax__.axis('off')
# plt.subplots_adjust(wspace=0.015, hspace=0.01)
# plt.subplots_adjust(wspace=0.015, hspace=0.01)

fig.patch.set_alpha(0.)
plt.tight_layout(pad=0, h_pad=0.00, w_pad=0.00)

def edit_label(label):
    if label == 'ACP':
        return 'Abdominal'
    elif label == 'HCP':
        return 'Brain Tv.'
    elif label == 'FLP':
        return 'Femur'
    elif label == 'PROFILE':
        return 'Profile'
    elif label == 'SPINE_SAG':
        return 'Spine Sag.'
    elif label == 'SPINE_COR':
        return 'Spine Cor.'
    return label


def put_text(img, label, correct):
    # font = cv2.FONT_HERSHEY_DUPLEX
    font = cv2.FONT_HERSHEY_SIMPLEX
    # font = cv2.FONT_HERSHEY_PLAIN
    font_scale = 1.2
    thickness = 2
    padding = 2
    color = (3, 255, 3) if correct else (255, 55, 55)
    # rectangle_bgr = (255, 255, 255)
    # rectangle_bgr = (160, 160, 160)
    rectangle_bgr = (55, 55, 55)
    text_offset_x = 1
    # set the text start position
    text_offset_y = img.shape[0] - 10

    text = edit_label(label_mapping[label])

    # get the width and height of the text box
    (text_width, text_height) = cv2.getTextSize(
        text, font, fontScale=font_scale, thickness=thickness)[0]
    # make the coords of the box with a small padding of two pixels
    box_coords = ((text_offset_x - 1, text_offset_y + 10),
                  (text_offset_x + text_width + 2, text_offset_y - text_height - 4))
    cv2.rectangle(img, box_coords[0], box_coords[1], rectangle_bgr, cv2.FILLED)
    cv2.putText(img, text, (text_offset_x, text_offset_y), font,
                fontScale=font_scale, color=color, thickness=thickness,
                lineType=cv2.LINE_AA)

    # return img

for i, index in enumerate(indices):
    frame, target = dataset[index]
    frame = to_numpy(frame)
    frame = np.uint8(255. * rescale_np(frame[0, :, :]))
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    put_text(frame, target, True)
    # text = edit_label(label_mapping[target])
    # frame = cv2.putText(
    #     frame, text, (0, 210),
    #     cv2.FONT_HERSHEY_SIMPLEX, 1.2, (3, 255, 3), thickness=2)
    # ax[i, 0].imshow(frame)
    ax[i][0].imshow(frame)
    # ax[i, 0].set_ylabel(str(index))

    for m in range(n_models):

        for n in range(n_nn):
            idx = nn_results[m][0][n + 1, i]
            neighbour, label = dataset[idx]
            neighbour = to_numpy(neighbour)
            neighbour = np.uint8(255. * rescale_np(neighbour[0, :, :]))
            neighbour = cv2.cvtColor(neighbour, cv2.COLOR_GRAY2BGR)
            put_text(neighbour, label, label == target)
            # color = (3, 255, 3) if label == target else (255, 3, 3)
            # text = edit_label(label_mapping[label])
            # neighbour = cv2.putText(
            #     neighbour, text, (0, 210),
            #     cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, thickness=2)
            # ax[i, 1 + m * n_nn + n].imshow(neighbour)
            ax[i][1 + m * n_nn + n].imshow(neighbour)

plt.show()

plt.savefig("nearest_neighbours.svg")
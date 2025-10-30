
import torch
from usgazenet.retrain import ReTrainer
import numpy as np
import pickle
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
import sklearn.metrics
import matplotlib.pyplot as plt
# from usgazenet.retrain import plot_confusion_matrix
import pandas as pd
import seaborn as sns
from pathlib import Path
import sklearn.manifold
import matplotlib as mpl
from sklearn.decomposition import PCA

sns.set(style="darkgrid")

to_numpy = ReTrainer.to_numpy


arch = 'resnext'
# arch = 'vgg'

if arch == 'resnext':
    sal_models = [
        "2018-11-23_15:45_se_resnext50_16x4d_usgn_64_dil_xVal0",
        "2018-11-23_15:47_se_resnext50_16x4d_usgn_64_dil_xVal1",
        "2018-11-23_15:48_se_resnext50_16x4d_usgn_64_dil_xVal2",
    ]

    gaze_models = [
        "2018-11-22_14:44_se_resnext50_16x4d_usgn_64_gaze_xVal0",
        "2018-11-22_22:16_se_resnext50_16x4d_usgn_64_gaze_xVal1",
        "2018-11-22_17:07_se_resnext50_16x4d_usgn_64_gaze_xVal2",
    ]

elif arch == 'vgg':
    sal_models = [
        "2018-11-26_20:15_vgg16_xVal0",
        "2018-11-26_10:26_vgg16_xVal1",
        "2018-11-26_10:26_vgg16_xVal2",
    ]

    gaze_models = [
        "2018-11-26_20:14_vgg16_xVal0",
        "2018-11-26_17:34_vgg16_xVal1",
        "2018-11-27_02:24_vgg16_xVal2",
    ]

sal_models = ["saliency/" + m for m in sal_models]
gaze_models = ["gaze/" + m for m in gaze_models]

model_dir = "/local/ball4916/train/US-GazeNet/current/"



x_val_range = 3
# model_range = 4
models = ['Random', 'Saliency', 'Gaze', 'SonoNet']
# models = ['Saliency', 'Random']
# models = ['Random', 'Saliency', 'SonoNet']
# rm_layers = [0, 4]
# rm_layers = [0, 2, 4]
rm_layers = [0, 1, 2, 3, 4]

trainer = None
tsne_results = []
x_val = 0
rm_n_layers_tsne = [3, 1, 1, 0]
do_pca = False

trainer = ReTrainer(
    model_name='sononet', num_workers=0, fine_tune='last',
    cfg_folder='SP_regress', x_val_step=x_val)

for model_idx, model in enumerate(models):

    this_model_dir = None
    if model != 'SonoNet':
        if model == 'Gaze':
            model_dirs = gaze_models
        else:
            model_dirs = sal_models
        this_model_dir = model_dir + model_dirs[x_val]
        this_model_dir = Path(this_model_dir).expanduser().resolve()

    trainer.load_weights = model != 'Random'
    trainer.model_dir = this_model_dir
    trainer._model_name = 'sononet' if model == 'SonoNet' else None

    rm_n_layers = rm_n_layers_tsne[model_idx]
    trainer.fine_tune = 'last-' + str(rm_n_layers)
    trainer._model = None

    features_val = None
    targets_val = None
    trainer.model.eval()
    eval_dl = DataLoader(
        trainer.datasets['val'], pin_memory=trainer.device.type == 'cuda',
        batch_size=trainer.config['dataloader']['val']['batch_size'],
        num_workers=trainer.num_workers, drop_last=False)
    with torch.set_grad_enabled(False):
        for i_batch, (batch, targets_val_) in enumerate(eval_dl):
            targets_val_ = to_numpy(targets_val_).flatten()
            if targets_val is None:
                targets_val = targets_val_
            else:
                targets_val = np.append(targets_val, targets_val_)
            batch = batch.requires_grad_(False).to(trainer.device)
            features_val_ = trainer.model(batch)[1]
            features_val_ = to_numpy(features_val_)

            if features_val is None:
                features_val = features_val_
            else:
                features_val = np.append(
                    features_val, features_val_, axis=0)

    labels = list(trainer.datasets['val'].label_mapping.keys())
    classes = trainer.datasets['val'].classes

    if do_pca:
        pca = PCA(n_components=100, random_state=0)
        features_val = pca.fit_transform(features_val)

    # Y = tsne(features_val, 2, 50, 20.0)
    tsne = sklearn.manifold.TSNE(n_iter=5000, verbose=1, random_state=0)
    Y = tsne.fit_transform(features_val)
    tsne_results.append((Y, targets_val, classes))



# classes_ = ["ACP", "FLP", "HCP", "SOB", "PROFILE", "SPINE_SAG", "SPINE_COR",
#             "NOSE_LIPS", "KIDNEYS_CORONAL", "4CH", "3VT", "LVOT", "RVOT", "BG",]
# order = ['HCP', 'SOB',  '4CH', '3VT', 'LVOT', 'RVOT', ]
order = ['BG', 'HCP', 'SOB', 'ACP', 'FLP', 'PROFILE', 'NOSE_LIPS',
         # 'KIDNEYS_CORONAL', 'SPINE_COR', 'SPINE_SAG', '4CH', '3VT', 'LVOT', 'RVOT', 'BG']
         'KIDNEYS_CORONAL', 'SPINE_COR', 'SPINE_SAG', '4CH', 'LVOT', 'RVOT', '3VT', 'BG']
color_map = plt.cm.tab20.colors
# colors = [15, 0, 1, 10, 6, 4, 5, 2, 3, 7, 8, 11, 9, 13,]
# colors = [15, 0, 1, 10, 6, 4, 5, 2, 3, 7, 8, 12, 9, 13,]
# colors = [15, 0, 1, 10, 6, 4, 5, 2, 15, 16, 8, 9, 12, 13,]
colors = [15, 0, 1, 10, 6, 4, 5, 2, 15, 16, 8, 9, 12, 13,]


anatomies = ["Abdominal", "Femur", "Brain (Tv.)", "Brain (Cb.)", "Profile",
             "Spine (sag.)", "Spine (cor.)", "Lips", "Kidneys",
             "4CH", "3VT", "LVOT", "RVOT", "Background",]

classes_ = ["ACP", "FLP", "HCP", "SOB", "PROFILE", "SPINE_SAG", "SPINE_COR",
            "NOSE_LIPS", "KIDNEYS_CORONAL", "4CH", "3VT", "LVOT", "RVOT", "BG",]

ana2class = dict(zip(anatomies, classes_))
class2ana = dict(zip(classes_, anatomies))

# sns.set_style("whitegrid", {"lines.solid_capstyle": "butt"})
sns.set_style("whitegrid", {"lines.solid_capstyle": "butt"})

# model_names = ['Random Feat.', 'Saliency-VAM', 'SonoNet']
model_names = ['Random Feat.', 'Saliency-VAM', 'Gaze-VAM', 'SonoNet']
model_order = [0,2,1,3]
model_names = [model_names[i] for i in model_order]
tsne_results = [tsne_results[i] for i in model_order]
rm_n_layers_tsne = [rm_n_layers_tsne[i] for i in model_order]

x_signs = [1, 1, 1, 1]
y_signs = [-1, -1, 1, -1]
flip = [False, True, True, False]
layers = [4, 4, 4, 5]
darker = 0.9


fig, axes = plt.subplots(1, len(tsne_results), figsize=(9, 2.8), sharey=False)

for model_idx, model in enumerate(model_names):
    Y, targets_val, classes = tsne_results[model_idx]
    ax = axes[model_idx]
    # plt.figure()
    # ax = plt.gca()
    for class_, color_idx in zip(order, colors):
        if class_ == 'BG':
            continue
        idx = classes.index(class_)
        class_idxes = np.argwhere(targets_val == idx)
        ax.scatter(x_signs[model_idx] * Y[class_idxes, int(flip[model_idx])],
                   y_signs[model_idx] * Y[class_idxes, int(not flip[model_idx])],
                   s=3, label=class2ana[class_],
                   color=[darker * c for c in color_map[color_idx]],
                   edgecolors=None,
                   # marker='x')
                   )
        ax.set_facecolor('white')
        # for child in ax.get_children():
        #     if isinstance(child, mpl.spines.Spine):
        #         child.set_color('black')
    if model_idx == 0:
        lgnd = ax.legend(loc='upper left', frameon=False, ncol=7,
                         # bbox_to_anchor=(-0.03, 1.26),
                         # bbox_to_anchor=(-0.08, 1.26),
                         bbox_to_anchor=(0.12, 1.26),
                         handletextpad=0.06,
                         columnspacing=1)
        for i in range(13):
            lgnd.legendHandles[i]._sizes = [20]
        # plt.legend()
        # ax.set_ylabel('C1')
    # ax.set_xlabel(f'C2, {model}')
    ax.set_xlabel(f'{model} (layer {5 - rm_n_layers_tsne[model_idx]})')
    ax.grid('off')
    ax.set_yticks([])
    ax.set_xticks([])

plt.subplots_adjust(left=0.001, bottom=0.08, right=0.999, top=0.84, wspace=0.02)
plt.show()


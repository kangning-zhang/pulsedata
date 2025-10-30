
import torch
from usgazenet.retrain import ReTrainer
import numpy as np
import pickle
import sklearn.metrics
import matplotlib.pyplot as plt
from usgazenet.retrain import plot_confusion_matrix
from mpl_toolkits.axes_grid1 import make_axes_locatable
import itertools
import pandas as pd
import seaborn as sns
sns.set(style="darkgrid")

to_numpy = ReTrainer.to_numpy


arch = 'resnext'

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

sono_models = [
    "2018-11-22_14:44_se_resnext50_16x4d_usgn_64_gaze_xVal0",
    "2018-11-22_22:16_se_resnext50_16x4d_usgn_64_gaze_xVal1",
    "2018-11-22_17:07_se_resnext50_16x4d_usgn_64_gaze_xVal2",
]
sono_models = ["sononet/" + m for m in sono_models]

model_dir = "/local/ball4916/train/US-GazeNet/current/"

x_val_range = 3
models = ['Random', 'Saliency', 'Gaze', 'SonoNet']
fine_tune_am = 'all'


def get_classifier(x_val, model):
    if model != 'SonoNet':
        model_dirs = sono_models
        fine_tune = 'all'
    elif model == 'Gaze':
        model_dirs = gaze_models
        fine_tune = fine_tune_am
    elif model == 'Saliency':
        model_dirs = sal_models
        fine_tune = fine_tune_am
    else:
        model_dirs = sal_models
        fine_tune = 'all'
    this_classifier_dir = model_dir + model_dirs[x_val]

    trainer = ReTrainer(
        model_name='sononet_original' if model == 'SonoNet' else None,
        classifier_dir=this_classifier_dir, num_workers=4, fine_tune=fine_tune,
        load_weights=model != 'Random', x_val_step=x_val)

    return trainer

generate_results = False

if generate_results:
    results = []
    cnf_matrix_sum = None
    for x_val in range(x_val_range):
        print(f"x-val {x_val}")

        for model_idx, model in enumerate(models):
            print(f"\nModel: {model}")

            trainer = get_classifier(x_val, model)
            targets_val, pred_y, report, cnf_matrix = trainer.eval()

            labels = list(trainer.datasets['val'].label_mapping.keys())
            classes = trainer.datasets['val'].classes
            this_model_dir = str(trainer.model_dir)
            classifier_dir = str(trainer.dir)

            results.append((
                x_val, model, this_model_dir, classifier_dir, labels, classes,
                targets_val, pred_y, report))
            print(f"f1: {report['macro avg']['f1-score']}")

            del trainer
            torch.cuda.empty_cache()

else:
    with open('retrain_results_with_so.pkl', 'rb') as f:
        results = pickle.load(f)


def compute_macro_avg(report, metric):
    avg = 0
    num_items = 0
    for key, val in report.items():
        if 'avg' in key or key == 'BG': continue
        avg += val[metric]
        num_items += 1
    return avg / num_items

anatomies = [
    "Abdominal",
    "Femur",
    "Brain (Tv.)",
    "Brain (Cb.)",
    "Profile",
    "Spine (sag.)",
    "Spine (cor.)",
    # "Nose-Lips",
    "Lips",
    "Kidneys",
    "4CH",
    "3VT",
    "LVOT",
    "RVOT",
    "Background",
]

classes_ = [
    "ACP",
    "FLP",
    "HCP",
    "SOB",
    "PROFILE",
    "SPINE_SAG",
    "SPINE_COR",
    "NOSE_LIPS",
    "KIDNEYS_CORONAL",
    "4CH",
    "3VT",
    "LVOT",
    "RVOT",
    "BG",
]

sononet_labels = [
    '3VT',
    '4CH',
    'ACP',
    'BG',
    'SOB',
    'HCP',
    'FLP',
    'KIDNEYS_CORONAL',
    'NOSE_LIPS',
    'LVOT',
    'PROFILE',
    'RVOT',
    'SPINE_COR',
    'SPINE_SAG'
]

sononet_f1scores = {
    # 'HCP':          0.93,
    # 'SOB':          0.92,
    # 'PROFILE':      0.61,
    # 'NOSE_LIPS':    0.89,
    # 'ACP':          0.92,
    # 'KIDNEYS_CORONAL': 0.77,
    # 'FLP':          0.90,
    # 'SPINE_COR':    0.81,
    # 'SPINE_SAG':    0.71,
    # '4CH':          0.77,
    # '3VV':          0.63,
    # 'RVOT':         0.59,
    # 'LVOT':         0.78,
    # 'BG':           0.99,
    'Precision':    0.81,
    'Recall':       0.86,
    'F1-score':     0.83,
}

ana2class = dict(zip(anatomies, classes_))
class2ana = dict(zip(classes_, anatomies))

metrics = ["Precision", "Recall", "F1-score"]
upper_values = np.zeros((3, 4, 3))
cnf_matrices = [np.zeros((len(anatomies),) * 2), np.zeros((len(anatomies),) * 2)]
# cnf_indices = (1,3)
cnf_indices = (0,)
cnf_classes = []
all_cnf_matrices = [[] for _ in cnf_indices]
for x_val in range(3):
    for model_idx in range(4):
        x_val, model, this_model_dir, classifier_dir, labels, classes,\
            targets_val, pred_y, report = results[x_val * 4 + model_idx]

        if model_idx in cnf_indices:
            cnf_matrix = sklearn.metrics.confusion_matrix(targets_val, pred_y)
            order = [classes.index(c) for c in classes_]
            cnf_matrix = cnf_matrix[order, :]
            cnf_matrix = cnf_matrix[:, order]
            all_cnf_matrices[cnf_indices.index(model_idx)].append(cnf_matrix)
            cnf_matrices[cnf_indices.index(model_idx)] += cnf_matrix

        for metric_idx, metric in enumerate(metrics):
            upper_values[metric_idx, model_idx, x_val] =\
                compute_macro_avg(report, metric.lower())

lower_values = np.zeros((len(anatomies), 4, 3))
metric = 'f1-score'
# metric = 'precision'
for x_val in range(3):
    for model_idx in range(4):
        x_val, model, this_model_dir, classifier_dir, labels, classes,\
            targets_val, pred_y, report = results[x_val * 4 + model_idx]
        for ana_idx, ana in enumerate(anatomies):
            this_class = ana2class[ana]
            lower_values[ana_idx, model_idx, x_val] = report[this_class][metric]


# order = [classes.index(c) for c in classes_]
cnf_idx = 1
order = np.append(np.flip(np.argsort(np.mean(lower_values[:-1, cnf_idx,:], axis=1))), 13)

fig, axes = plt.subplots(1, len(cnf_matrices),
                         figsize=(12, 6))
                         # figsize=(10, 5))

for idx, cnf_matrix in enumerate(cnf_matrices):

    cnf_matrix = cnf_matrix.copy()
    cnf_matrix = cnf_matrix[order, :]
    cnf_matrix = cnf_matrix[:, order]

    cm = cnf_matrix.astype(np.uint64)

    classes = [anatomies[idx] for idx in order]
    normalize = 1
    title = None
    cmap = plt.cm.Blues
    thresh = 0.5
    colorbar = False

    ax = axes[idx]
    cm_scaled = None
    if normalize > 0:
        cm_scaled = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        im = ax.imshow(cm_scaled, interpolation='nearest', cmap=cmap)
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)

    if title is not None:
        plt.title(title, fontsize=14)
    if colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
    plt.sca(ax)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right', fontsize=14)

    if idx == 0:
        plt.yticks(tick_marks, classes, fontsize=14)
    else:
        plt.yticks([])

    if normalize > 1:
        cm = cm_scaled
    print(cm)

    fmt = '.2f' if normalize > 1 else 'd'
    # thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm_scaled[i, j] > thresh else "black",
                 fontsize=10)

    if idx == 0:
        plt.ylabel('True label', fontsize=14)
    # plt.xlabel('Predicted label', fontsize=14)
    plt.grid(False)

    # plt.text(-0.045 if idx == 1 else -0.25, 1, ['a)', 'b)'][idx], horizontalalignment='left',
    plt.text(-0.055 if idx == 1 else -0.34, 1, ['a)', 'b)'][idx], horizontalalignment='left',
        verticalalignment='top', transform = ax.transAxes, fontsize=14)


plt.tight_layout(pad=0.02)
# plt.subplots_adjust(left=0.1, right=1.0, wspace=0.0, top=0.99, bottom=0.15)
plt.subplots_adjust(left=0.13, right=1.0, wspace=0.0, top=0.99, bottom=0.2)
plt.show()


# plot_confusion_matrix(cnf_matrix, [class2ana[c] for c in classes])
# plot_confusion_matrix(cnf_matrix, [anatomies[idx] for idx in order],
#                       # title="Saliency-FT Confusion Matrix",
#                       title=None,
#                       figsize=(6.2,6))


# max_delta = np.mean(lower_values, axis=2)
# max_delta = max_delta[:,1:3] - max_delta[:,0][:,np.newaxis]
# max_delta = np.max(max_delta,axis=1)

sal_delta = upper_values[:,1,:] - upper_values[:,0,:]
upper_values = np.insert(upper_values, 3, sal_delta, axis=1)

sal_delta = lower_values[:,1,:] - lower_values[:,0,:]
lower_values = np.insert(lower_values, 3, sal_delta, axis=1)


n_ana = len(anatomies)
sorter = 3
indices = np.flip(np.argsort(np.mean(lower_values[:n_ana-1,sorter,:], axis=1)))
indices = np.append(indices, [n_ana - 1])

this_anatomies = [anatomies[idx] for idx in indices]
lower_values = lower_values[indices, :, :]
# lower_values = np.take_along_axis(lower_values, indices, axis=0)

all_values = np.append(upper_values, lower_values, axis=0)
all_keys = metrics + this_anatomies

all_values = all_values[:,[0,2,1,3,4],:]

latex = r""
for row, key in enumerate(all_keys):

    if row == 3:
        # latex += r"\midrule" + "\n" + r"\multicolumn{5}{l}{\emph{F1-scores " \
        #                               r"[\%] per standard plane:}}\\" + "\n"
        latex += r"\midrule" + "\n" + r"\multicolumn{5}{l}{\emph{F1-scores " \
                                      r"per class:}}\\" + "\n"
    # if key == anatomies[-1]:
    #     latex += r"\addlinespace"+ "\n"

    # if key in anatomies:
    #     latex += r"\quad "
    latex += key
    # if row <= 2:
    #     latex += r" [\%]"
    mean = np.mean(all_values[row, :, :], axis=1).flatten()
    std = np.std(all_values[row, :, :], axis=1).flatten()
    best_idx = np.argmax(mean[:3])
    best_idx_all = np.argmax(mean)
    for idx, (mean_, std_) in enumerate(zip(mean, std)):
        latex += r"& "
        if idx == best_idx or (idx == 4 and best_idx_all == 4):
            latex += r"{\bftab "
        if mean_ < 0.1:
            latex += r"\leavevmode\phantom{0}"
        latex += rf"{mean_ * 100:.1f}"
        if idx == best_idx or (idx == 4 and best_idx_all == 4):
            latex += r"}"
        latex += r" {\scriptsize $\pm$"
        if std_ < 0.1:
            latex += r"\leavevmode\phantom{0}"
        latex += rf"{std_ * 100:.1f}" + r"}"
    if key in sononet_f1scores:
        latex += rf" ({sononet_f1scores[key] * 100:.0f})"
    elif row >= 3 and ana2class[key] in sononet_f1scores:
        latex += rf" ({sononet_f1scores[ana2class[key]] * 100:.0f})"
    # else:
    #     latex += r"\leavevmode\phantom{ (78)}"
    latex += r"\\" + "\n"

print()
print(latex)


# Precision [\%]& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# Recall [\%]& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# F1-score [\%]& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \midrule
# \multicolumn{5}{l}{\emph{F1-scores [\%] per standard plane:}}\\
# \quad Abdominal& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Femur& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Brain (Tv.)& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Brain (Cb.)& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Profile& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Spine (Sag.)& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Spine (Cor.)& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Nose-Lips& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Kidneys& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad 4CH& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad 3VT& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad LVOT& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad RVOT& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\
# \quad Background& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}& 90.0 {\scriptsize $\pm$0.6}\\




# df = pd.DataFrame(columns=['x-val', 'Model', 'Layer', 'F1-score'])
# for x_val, model, labels, classes, targets_val, pred_y, report in results:
#     df = df.append({
#         'x-val': x_val, 'Model': model, 'Layer': layer_idx + 1,
#         'F1-score':results[x_val][model_idx][layer_idx][-1]\
#             ['macro avg']['f1-score']
#     }, ignore_index=True)
#
# sns.lineplot(x='Layer', y='F1-score', hue='Model', data=df)
#
# this_result = results[0][0]
# f1_array = [res[-1]['macro avg']['f1-score'] for res in this_result]
# data = pd.DataFrame(f1_array)
# sns.lineplot(y=np.array(f1_array + [f-0.1 for f in f1_array]), x=list(range(4)) + list(range(4)))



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
# models = ['Saliency', 'Gaze', 'SonoNet']
# rm_layers = [0]
# rm_layers = [0, 2, 4]
rm_layers = [0, 1, 2, 3, 4]
balance_bg = 0

results = []
trainer = None
for x_val in range(x_val_range):
    print(f"\n============== x-val {x_val} ==============")
    results.append([])

    del trainer
    trainer = ReTrainer(
        model_name='sononet', num_workers=4, fine_tune='last',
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

        print(f"\n======= Model {model} =======\n{this_model_dir}")
        results[x_val].append([])
        for layer_idx, rm_n_layers in enumerate(reversed(rm_layers)):
            print(f'Removing {rm_n_layers} layers')
            trainer.fine_tune = 'last-' + str(rm_n_layers)
            trainer._model = None

            # trainer.fit_pre()
            # results = trainer.eval()
            # results[model_idx][x_val].append(results)

            features = None
            targets = None
            trainer.model.eval()
            with torch.set_grad_enabled(False):
                for i_batch, (batch, targets_) in enumerate(trainer.dataloaders['train']):
                    targets_ = to_numpy(targets_).flatten()
                    if targets is None:
                        targets = targets_
                    else:
                        targets = np.append(targets, targets_)
                    batch = batch.requires_grad_(False).to(trainer.device)
                    features_ = trainer.model(batch)[1]
                    features_ = to_numpy(features_)

                    if features is None:
                        features = features_
                    else:
                        features = np.append(features, features_, axis=0)
            print(f"\nFeature shape: {features.shape}")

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

            # features_val = features_val / np.sqrt(
            #     np.sum(np.square(features_val), axis=1))[:, None]

            if balance_bg:
                class_weight = {idx: 1 for idx in range(len(classes))}
                class_weight[classes.index('BG')] = balance_bg
            else:
                class_weight = 'balanced'

            clf = LogisticRegression(C=100,
                                     class_weight=class_weight,
                                     solver='lbfgs',
                                     # solver='sag',
                                     multi_class='multinomial',
                                     max_iter=20000,
                                     # max_iter=1000,
                                     warm_start=False,
                                     # warm_start=True,
                                     tol=1e-3,
                                     random_state=0,
                                     n_jobs=-1)

            results_ = []
            prec, rec, f1 = (np.array([]),) * 3
            C_array = np.logspace(-1, 5, num=16)
            for C in C_array:
                print(C)
                clf.C = C
                clf.fit(features, targets)
                pred_val = clf.predict(features_val)
                report = sklearn.metrics.classification_report(
                    targets_val, pred_val,
                    labels=labels,
                    target_names=classes,
                    output_dict=True)
                results_.append(report)
                macro = report['macro avg']
                prec = np.append(prec, macro['precision'])
                rec = np.append(rec, macro['recall'])
                f1 = np.append(f1, macro['f1-score'])

            # fig, ax = plt.subplots(3, 1, figsize=(8, 16))
            # for res_idx, result in enumerate([prec, rec, f1]):
            #     ax[res_idx].semilogx(C_array, result, )
            # plt.show()
            #
            # cnf_matrix = sklearn.metrics.confusion_matrix(targets_val, pred_val)
            # plot_confusion_matrix(cnf_matrix, classes)

            best_idx = np.argmax(f1)
            best_C = C_array[best_idx]
            clf.C = best_C
            clf.fit(features, targets)
            pred_val = clf.predict(features_val)
            report = sklearn.metrics.classification_report(
                targets_val, pred_val,
                labels=labels,
                target_names=classes,
                output_dict=True)
            results[x_val][model_idx].append((
                x_val, model, layer_idx + 1, rm_n_layers, labels, classes,
                best_C, targets_val, pred_val, report))
            print(f"rm n layers: {rm_n_layers}, best C: {best_C:.0f}, "
                  f"f1: {report['macro avg']['f1-score']}\n")

            del clf
            torch.cuda.empty_cache()

        # if model_idx + 1 == model_range:
        #     break


with open(f'softmax_results_{arch}_bg_{float(balance_bg):.1f}.pkl', 'wb') as f:
    pickle.dump([results, models, rm_layers], f)

# with open('softmax_results_final.pkl', 'rb') as f:
#     data = pickle.load(f)
#     results, models, rm_layers = data

def compute_macro_avg(report, metric):
    avg = 0
    num_items = 0
    for key, val in report.items():
        if 'val' in key or key == 'BG': continue
        avg += val[metric]
        num_items += 1
    return avg / num_items

models = ['Random', 'Saliency', 'Gaze', 'SonoNet']
model_names = ['Random Feat.', 'Saliency-VAM', 'Gaze-VAM', 'SonoNet']
df = pd.DataFrame(columns=['x-val', 'Model', 'CNN Layer', 'Precision [%]',
                           'Recall [%]', 'F1-score [%]'])
data = np.zeros((3, len(models), len(rm_layers), len(results)))
for x_val_ in range(len(results)):
    for model_idx_, model_, model_name in zip(
            range(len(results[x_val_])), models, model_names):
        for layer_idx_, rm_n_layers in enumerate(reversed(rm_layers)):
            this_report = results[x_val_][model_idx_][layer_idx_][-1]
            df = df.append({
                'x-val': x_val_, 'Model': model_name, 'CNN Layer': layer_idx_ + 1,
                'Precision [%]': compute_macro_avg(this_report, 'precision') * 100,
                'Recall [%]': compute_macro_avg(this_report, 'recall') * 100,
                'F1-score [%]': compute_macro_avg(this_report, 'f1-score') * 100,
                # 'Precision [%]': this_report['macro avg']['precision'] * 100,
                # 'Recall [%]': this_report['macro avg']['recall'] * 100,
                # 'F1-score [%]': this_report['macro avg']['f1-score'] * 100
            }, ignore_index=True)
            for m_idx, metric in enumerate(['precision', 'recall', 'f1-score']):
                data[m_idx, model_idx_, layer_idx_, x_val_] = compute_macro_avg(this_report, metric)

        # if model_idx + 1 == len(results[x_val]):
        #     break

sns.set_style("whitegrid", {"lines.solid_capstyle": "butt"})
# sns.set_style("whitegrid", {"lines.solid_capstyle": "butt", "font.family": "serif"})

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
# plt.tight_layout(pad=1.5, w_pad=1.5, h_pad=0.2)
# plt.subplots_adjust(left=0.053, right=0.99, wspace=0.25, top=0.95, bottom=0.15)
plt.subplots_adjust(left=0.053, right=0.99, wspace=0.25, top=0.88, bottom=0.15)

def plot_metrics(ax, metric, idx):
    # sns.lineplot(x='Layer', y=metric, hue='Model', data=df, ci='sd')
    # sns.pointplot(x='Layer', y=metric, hue='Model', data=df, ci='sd', capsize=.2)
    # sns.pointplot(x='Layer', y=metric, hue='Model', data=df, ci='sd', capsize=.2,
    #               markers=["^", "o", "x", "s"], linestyles=["--", "-", "-", ":"],
    #               scale=0.5)
    # sns.relplot(x='Layer', y=metric, hue='Model', data=df, ci='sd', kind="line")
    ax = sns.barplot(x='CNN Layer', y=metric, hue='Model', data=df, ci='sd',
                capsize=0.1, errwidth=1,
                     # hue_order=["Random", "Gaze", "Saliency", "SonoNet"],
                     hue_order=['Random Feat.', 'Gaze-VAM', 'Saliency-VAM', 'SonoNet'],
                     edgecolor=(0.4,0.4,0.4,1.0), palette="muted", ax=ax)
    # ax = sns.boxplot(x='Layer', y=metric, hue='Model', data=df, width=1)
    # ax = sns.pointplot(x='Layer', y=metric, hue='Model', data=df.groupby(['Model', 'Layer'], as_index=False).mean(), scale=0.5, ax=ax)
    # ax = sns.catplot(x='Layer', y=metric, hue='Model', data=df, ax=ax)

    # import  matplotlib as mpl
    # mpl.rcParams['hatch.linewidth'] = 1.0
    # mpl.rcParams['hatch.color'] = (1.,1.,1.,1.)

    import itertools
    num_locations = 5
    # hatches = itertools.cycle(['/', '//', '+', '-', 'x', '\\', '*', 'o', 'O', '.'])
    hatches = itertools.cycle(['x', '/', '//', '\\'])
    for i, bar in enumerate(ax.patches):
        if i % num_locations == 0:
            hatch = next(hatches)
        bar.set_hatch(hatch)

    ax.set_yticks(list(range(0,90,10)))

    if idx == 0:
        # ax.legend(loc='upper left', bbox_to_anchor=(0.5, 1.1), ncol=3, fancybox=True, shadow=True)
        # ax.legend(loc='upper left', fancybox=True, shadow=True, ncol=2, bbox_to_anchor=(-0.04, 1.06))
        # ax.legend(loc='upper left', fancybox=True, shadow=True, ncol=2, bbox_to_anchor=(-0.0, 1.0))
        # ax.legend(loc='upper left', fancybox=True, shadow=True, ncol=4, bbox_to_anchor=(0.0, 1.2))
        # ax.legend(loc='upper left', frameon=False, ncol=4, bbox_to_anchor=(-0.18, 1.17))
        ax.legend(loc='upper left', frameon=False, ncol=4, bbox_to_anchor=(-0.04, 1.17))

        # ax.legend(loc='upper left', fancybox=False, shadow=False, ncol=4, bbox_to_anchor=(-0.18, 1.17))
        # ax.legend(loc='upper left', fancybox=False, shadow=False, ncol=4, bbox_to_anchor=(0.70, 1.17))
    else:
        ax.get_legend().remove()

    ax.set_ylim(0, 87)


for idx, (ax, metric) in enumerate(zip(
        axes, ['Precision [%]', 'Recall [%]', 'F1-score [%]'])):
    plot_metrics(ax, metric, idx)
plt.show()

# plt.xticks(list(range(1,6)))
# plt.xlim(0.5, 5.5)

# this_result = results[0][0]
# f1_array = [res[-1]['macro avg']['f1-score'] for res in this_result]
# data = pd.DataFrame(f1_array)
# sns.lineplot(y=np.array(f1_array + [f-0.1 for f in f1_array]), x=list(range(4)) + list(range(4)))

print(np.mean(data[2, 2, 3, :]))
print(np.std(data[2, 2, 3, :]))
print(np.mean(data[2, 1, 4, :]))
print(np.std(data[2, 1, 4, :]))
print(np.mean(data[2, 3, 4, :]))
print(np.std(data[2, 3, 4, :]))
print(np.mean(data[2, 0, 1, :]))
print(np.std(data[2, 0, 1, :]))
print(np.mean(data[2, 3, 3, :]) - np.mean(data[2, 1, 3, :]))



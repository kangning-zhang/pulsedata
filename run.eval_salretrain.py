import json
from pathlib import Path
import numpy as np

base_path = Path('/home/engs2041/Documents/US-GazeNet/train_dir/salretrain')


model_folders_dict = {
    'rand': [
        '2019-10-09_21:28_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal0',
        '2019-10-10_00:39_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal0',
        '2019-10-10_19:09_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal1',
        '2019-10-10_14:01_se_resnext50_16x4d_usgn_64_dil_scratch_all_128_xVal2',
    ],
    # 'sononet': [
        # '2019-10-10_13:16_sononet_dil_pretrained_last_128_xVal0',
        # '2019-10-10_20:08_sononet_dil_pretrained_last_128_xVal1',
        # '2019-10-10_15:13_sononet_dil_pretrained_last_128_xVal2',
#    ]
}

saliency_metrics = ['kld', 'nss', 'auc-j', 'cc', 'sim']
# saliency_metrics = ['auc-j', 'sim', 'cc', 'nss', 'kld']
# saliency_metrics = ['sim', 'cc', 'nss', 'kld']

scores = {}
for model, model_folders in model_folders_dict.items():
    scores[model] = []

    for folder in model_folders:
        model_path = base_path / 'saliency' / folder

        with open(model_path / 'best_epoch.dat', 'r') as f:
            best_epoch = int(f.readline())

        with open(model_path / 'all_scalars.json', 'r') as f:
            scalars = json.load(f)

        scores[model].append(
            [scalars['saliency'][metric][str(best_epoch)]
             for metric in saliency_metrics])

print('Means')
print(', ' + ', '.join(saliency_metrics))
for model, model_scores in scores.items():
    # print(model)
    model_scores = np.array(model_scores)
    # print(', ' + ', '.join(saliency_metrics))
    # print('mean, ' + ', '.join([f"{score:.2f}" for score in np.mean(model_scores, axis=0)]))
    print(model + ', ' + ', '.join([f"{score:.2f}" for score in np.mean(model_scores, axis=0)]))
    # print('std, ' + ', '.join([f"{score:.2f}" for score in np.std(model_scores, axis=0)]))


print('\nStds')
print(', ' + ', '.join(saliency_metrics))
for model, model_scores in scores.items():
    # print(model)
    model_scores = np.array(model_scores)
    # print(', ' + ', '.join(saliency_metrics))
    # print('mean, ' + ', '.join([f"{score:.2f}" for score in np.mean(model_scores, axis=0)]))
    print(model + ', ' + ', '.join([f"{score:.2f}" for score in np.std(model_scores, axis=0)]))
    # print('std, ' + ', '.join([f"{score:.2f}" for score in np.std(model_scores, axis=0)]))

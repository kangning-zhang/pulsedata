
from pathlib import Path

import torch
from usgazenet.salretrain import SalReTrainer
import pickle

import os
os.environ['TRAIN_DIR']='/home/engs2041/Documents/US-GazeNet/train_dir'
os.environ['LOCAL_DATA_DIR']='~/DiskSSD/Datasets/PULSE/Cached_data_sal/'
os.environ['PULSE_DATA_DIR']='/netshares/ibme_biomedia/Projects_1/pulse2/'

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

else:
    raise NotImplementedError

sal_models = ["saliency/" + m for m in sal_models]
gaze_models = ["gaze/" + m for m in gaze_models]

model_dir = "/local/ball4916/btrain/US-GazeNet/salretrain/"

# x_val_range = [1]
x_val_range = [0,1,2]
models = []
# models = ['SonoNet']
# models = ['Random', 'SonoNet']
# models = ['SonoNet', 'Random']
# num_sample_list = [128, 1024, 8192]
# num_sample_list = [128]
num_sample_list = [8192]
# fine_tune_am = 'head'
fine_tune_am = 'last'
# fine_tune_am = 'all'

models += [
    # 'checkpoint.pth.tar',
    'model_best.pth.tar',
]

# rm_dilation = True
rm_dilation = False


def get_model(x_val, model, num_samples):
    config = {
        'model_dir': model_dir + sal_models[x_val],
        'fine_tune': fine_tune_am,
        'load_weights': True,
        'cfg_folder': 'salretrain',
        'load_weights_strict': True,
        'in_channels': 1,
    }
    if model == 'Random':
        config.update({
            'model_dir': None,
            'fine_tune': 'all',
            'load_weights': False,
            'cfg_folder': 'salretrain_scratch',
        })
    elif model == 'Gaze':
        config.update({
            'model_dir': model_dir + gaze_models[x_val],
        })
    elif model == 'Saliency':
        pass
    elif model =='SonoNet':
        config.update({
            'model_dir': None,
            'load_weights': True,  # Loaded by SonoNet class
            'cfg_folder': 'salretrain_sononet',
        })
    elif '.pth' in model:
        config.update({
            'model_dir': None,
            'load_weights': model,
            'cfg_folder': 'salretrain_jianbo',
            'load_weights_strict': False,
            'in_channels': 4,
        })
    else:
        raise NotImplementedError

    trainer = SalReTrainer(
        # num_workers=4, x_val_step=x_val, num_samples=num_samples,
        num_workers=2, x_val_step=x_val, num_samples=num_samples,
        rm_dilation=rm_dilation, **config)

    return trainer


for x_val in x_val_range:
    print(f"\nx-val {x_val}")

    for num_samples in num_sample_list:
        print(f"\nNum samples: {num_samples}")

        for model_idx, model in enumerate(models):
        # for model_idx, model in enumerate(reversed(models)):
            print(f"\nModel: {model}")

            trainer = get_model(x_val, model, num_samples)
            trainer.fit()

            del trainer
            torch.cuda.empty_cache()

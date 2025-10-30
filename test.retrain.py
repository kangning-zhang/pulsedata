
import torch
from usgazenet.retrain import ReTrainer
import pickle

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
models = ['Random', 'Saliency', 'Gaze', 'SonoNet']
# models = ['Saliency']
# fine_tune_am = 'pre_all_0-3'
fine_tune_am = 'all'


def get_model(x_val, model):
    this_model_dir, fine_tune = None, 'all'
    if model != 'SonoNet':
        if model == 'Gaze':
            model_dirs = gaze_models
            fine_tune = fine_tune_am
        elif model == 'Saliency':
            model_dirs = sal_models
            fine_tune = fine_tune_am
        else:
            model_dirs = sal_models
            fine_tune = 'all'
        this_model_dir = model_dir + model_dirs[x_val]

    trainer = ReTrainer(
        model_name='sononet_original' if model == 'SonoNet' else None,
        model_dir=this_model_dir, num_workers=4, fine_tune=fine_tune,
        load_weights=model != 'Random', x_val_step=x_val)

    return trainer

results = []
for x_val in range(x_val_range):
    print(f"\nx-val {x_val}")

    for model_idx, model in enumerate(models):
        print(f"\nModel: {model}")

        trainer = get_model(x_val, model)
        trainer.fit_pre()
        targets_val, pred_y, report, cnf_matrix = trainer.eval(save=False)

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


with open(f'retrain_results_sononet_original_{arch}.pkl', 'wb') as f:
    pickle.dump(results, f)

# with open('retrain_results_sononet_original.pkl', 'wb') as f:
#     pickle.dump(results, f)




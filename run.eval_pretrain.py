import json
from pathlib import Path
import numpy as np

base_dir = Path('/local/ball4916/train/US-GazeNet/current')

arch = 'resnext'

if arch == 'resnext':
    # sal_model_dirs = [
    #     "2018-11-22_14:42_se_resnext50_16x4d_usgn_64_dil_xVal0",
    #     "2018-11-22_20:06_se_resnext50_16x4d_usgn_64_dil_xVal1",
    #     "2018-11-22_14:47_se_resnext50_16x4d_usgn_64_dil_xVal2",
    # ]

    sal_model_dirs = [
        "2018-11-23_15:45_se_resnext50_16x4d_usgn_64_dil_xVal0",
        "2018-11-23_15:47_se_resnext50_16x4d_usgn_64_dil_xVal1",
        "2018-11-23_15:48_se_resnext50_16x4d_usgn_64_dil_xVal2",
    ]
    final_epoch = '5'

elif arch == 'vgg':
    sal_model_dirs = [
        "2018-11-26_20:15_vgg16_xVal0",
        "2018-11-26_10:26_vgg16_xVal1",
        "2018-11-26_10:26_vgg16_xVal2",
    ]
    final_epoch = '9'


sal_model_dirs = [base_dir / 'saliency' / sm for sm in sal_model_dirs]

saliency_metrics = ['auc-j','sim','cc','nss','kld']

scores = []
for dir_ in sal_model_dirs:

    with open(dir_ / 'all_scalars.json', 'r') as f:
        scalars = json.load(f)

    scores.append([score[final_epoch] for _, score in scalars['saliency'].items()])

mean_scores = np.mean(np.array(scores), axis=0)
mean_scores_std = np.std(np.array(scores), axis=0)
print(mean_scores)
print(mean_scores_std)



if arch == 'resnext':
    gaze_model_dirs = [
        "2018-11-22_14:44_se_resnext50_16x4d_usgn_64_gaze_xVal0",
        "2018-11-22_22:16_se_resnext50_16x4d_usgn_64_gaze_xVal1",
        "2018-11-22_17:07_se_resnext50_16x4d_usgn_64_gaze_xVal2",
    ]
    final_epoch = '9'

else:
    gaze_model_dirs = [
        "2018-11-26_20:14_vgg16_xVal0",
        "2018-11-26_17:34_vgg16_xVal1",
        "2018-11-27_02:24_vgg16_xVal2",
    ]
    final_epoch = '9'

gaze_model_dirs = [base_dir / 'gaze' / sm for sm in gaze_model_dirs]

diffs = []
for dir_ in gaze_model_dirs:

    with open(dir_ / 'all_scalars.json', 'r') as f:
        scalars = json.load(f)

    diffs.append(scalars['conv']['loss']['val'][final_epoch])

mean_diff = np.mean(np.array(diffs))
mean_diff_std = np.std(np.array(diffs))
print(mean_diff)
print(mean_diff_std)


baseline_smean = [0.85926556, 0.08493521, 0.14903848, 1.38507392, 3.40572812]
baseline_sstd = [0.0028996 , 0.00148469, 0.00431212, 0.04524212, 0.02206837]
gaze_mean = 54.35003922670308
gaze_std = 0.6463575180988052


# metrics = [r"AUC [\%] $\uparrow$", r"SIM [\%] $\uparrow$", r"CC [\%] $\uparrow$", r"NSS $\uparrow$", r"KLD $\downarrow$"]
metrics = [r"AUC [\%]", r"SIM [\%]", r"CC [\%]", r"NSS", r"KLD"]
precisions = [1, 1, 1, 2, 2]
factors = [100, 100, 100, 1, 1]

order = [4, 3, 0, 2, 1]
# KLD& NSS& AUC& CC& SIM&

means = [
    [baseline_smean[idx] for idx in order] + [gaze_mean],
    [mean_scores.tolist()[idx] for idx in order] + [mean_diff]]

stds = [
    [baseline_sstd[idx] for idx in order] + [gaze_std],
    [mean_scores_std.tolist()[idx] for idx in order] + [mean_diff_std]]

metrics = [metrics[idx] for idx in order]
precisions = [precisions[idx] for idx in order] + [1]
factors = [factors[idx] for idx in order] + [1]

titles = ["Baseline",  "Learned"]

latex = r""
for idx in range(2):
    latex += f"{titles[idx]}"
    for idx_, (mean, std, prec, fac) in enumerate(zip(
            means[idx], stds[idx], precisions, factors)):
        if idx == 0:
            latex += rf"& {fac * mean:.{prec}f}" + r" {\scriptsize $\pm$" + rf"{fac * std:.{prec}f}" + r"}"
        else:
            latex += r"& {" + rf"\bftab {fac * mean:.{prec}f}" + r"} {\scriptsize $\pm$" + rf"{fac * std:.{prec}f}" + r"}"
    latex += r"\\" + "\n"


# baseline_str = (
#     r"Baseline& {smean[0]:.2f}$\pm${sstd[0]:.2f}& {smean[1]:.2f}$\pm${sstd[1]:.2f}&" \
#     r"{smean[2]:.3f}$\pm${sstd[2]:.3f}& {smean[3]:.3f}$\pm${sstd[3]:.3f}&" \
#     r"{smean[4]:.3f}$\pm${sstd[4]:.3f}& {smean[5]:.1f}$\pm${sstd[5]:.1f}\\".format(
#         smean=[baseline_smean[idx] for idx in order] + [gaze_mean],
#         sstd=[baseline_sstd[idx] for idx in order] + [gaze_std],
#     ))
# learned_str = (
#     r"Learned& \bftab {smean[0]:.2f}$\pm${sstd[0]:.2f}&  \bftab {smean[1]:.2f}$\pm${sstd[1]:.2f}" \
#     r"&  \bftab{smean[2]:.3f}$\pm${sstd[2]:.3f}&  \bftab {smean[3]:.3f}$\pm${sstd[3]:.3f}" \
#     r"&  \bftab{smean[4]:.3f}$\pm${sstd[4]:.3f}&  \bftab {smean[5]:.1f}$\pm${sstd[5]:.1f}\\".format(
#         smean=[mean_scores.tolist()[idx] for idx in order] + [mean_diff],
#         sstd=[mean_scores_std.tolist()[idx] for idx in order] + [mean_diff_std],
#     ))

print(r"& " + r"& ".join(metrics) + r"& $\ell_2$-norm\\")
print(r"\midrule")
print(latex)


import torch
from usgazenet.train import PreTrainer

# train = PreTrainer(num_workers=8, saliency=False, temporal=False, debug=True)
# train = PreTrainer(num_workers=8, saliency=False, temporal=False)
# train = PreTrainer(num_workers=8, saliency=True, temporal=False, debug=True)
# train = PreTrainer(num_workers=8, saliency=True, temporal=False)

# train.fit()
# train.eval()

# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-05_20:32"
# train = PreTrainer(model_dir=model_dir, temporal=False, num_workers=0)
# train.phase = 'val'
# train.run_phase()

# for i in range(2,3):
i = 2

train = PreTrainer(
    num_workers=8, saliency=False, temporal=False, x_val_step=i)
    # num_workers=8, saliency=True, temporal=False, x_val_step=i)
train.fit()
del train
torch.cuda.empty_cache()

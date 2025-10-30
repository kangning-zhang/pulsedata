
from usgazenet.retrain_fastai import FAIReTrainer

# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-03_22:40"
# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-04_00:57"
# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-04_20:32"
# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-04_22:46"
# model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-05_20:32"
model_dir = "/local/ball4916/train/US-GazeNet/current/saliency/2018-10-17_15:50"

trainer = FAIReTrainer(model_dir=model_dir, num_workers=4)
# trainer = FAIReTrainer(model_dir=model_dir, num_workers=4, load_weights=False)
# trainer = FAIReTrainer(model_dir=model_dir, num_workers=0, load_weights=False)
# trainer.lr_find()
trainer.fit()
# trainer.interpret()

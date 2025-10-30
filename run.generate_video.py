from pathlib import Path
from importlib import reload
import sys
import copy
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch

import pulsepytools.pulsedata.data as pdata
from pulsepytools.utilities.image import rescale_np, overlay_heatmap
import usgazenet.train
usgazenet.train = reload(usgazenet.train)
from usgazenet.train import PreTrainer
from torch.utils.data.dataloader import default_collate

os.environ["PULSE_DATA_DIR"] = "/netshares/ibme_biomedia/Projects_1/pulse2"
os.environ["LOCAL_DATA_DIR"] = "/users/ball4916/bdata/pulse2/local/default"
os.environ["TRAIN_DIR"] = "/users/ball4916/train/US-GazeNet"

path = copy.deepcopy(sys.path)
sys.path.append('/local/ball4916/dphil/US-GazeNet/US-GazeNet')

saliency = True
# saliency = False
argmax = True


def reset_path():
    sys.path = path


if saliency:
    models = [
        "saliency/2018-11-23_15:45_se_resnext50_16x4d_usgn_64_dil_xVal0",
        "saliency/2018-11-23_15:47_se_resnext50_16x4d_usgn_64_dil_xVal1",
        "saliency/2018-11-23_15:48_se_resnext50_16x4d_usgn_64_dil_xVal2",
    ]

else:
    models = [
        "gaze/2018-11-22_14:44_se_resnext50_16x4d_usgn_64_gaze_xVal0",
        "gaze/2018-11-22_22:16_se_resnext50_16x4d_usgn_64_gaze_xVal1",
        "gaze/2018-11-22_17:07_se_resnext50_16x4d_usgn_64_gaze_xVal2",
    ]

model_dir = Path("/local/ball4916/train/US-GazeNet/current/")
x_val_step = 0
model_id = models[x_val_step]
model_dir = model_dir / model_id
planes = ('AC', 'HC', 'FL')
# min_seg_len = 150
min_seg_len = 200
batch_size = 32
frame_modulo = 8
num_workers = 4
# seg_len = 150
seg_len = 200


train = PreTrainer(model_dir=model_dir, saliency=saliency, temporal=False,
                   x_val_step=x_val_step)
# _ = train.model
train.model.eval()
train.set_datasets(phases=('val',))
dataset = train.datasets['val']


def collate_fn(batch):
    transposed = zip(*batch)
    return [default_collate(next(transposed)), tuple(next(transposed))]


class DatasetWrapper(torch.utils.data.Dataset):

    def __init__(self, scan, segment, frame_modulo):
        self.scan = scan
        self.segment = segment
        self.frame_modulo = frame_modulo
        self.frame_nrs = [fnr for fnr in range(segment[0], segment[1] + 1)
                          if (fnr - 1) % frame_modulo == 0]

    def __getitem__(self, item):
        frame_nr = self.frame_nrs[item]
        frame = self.scan.get_scaled_frame(
            frame_nr, dataset.pre_sf)
        frame = frame.astype(np.float32)
        frame = cv2.resize(frame, tuple(dataset.out_res),
                           interpolation=cv2.INTER_AREA)
        frame = dataset.preprocess_frame(frame)
        frame = frame[np.newaxis, :, :]
        return frame, frame_nr

    def __len__(self):
        return len(self.frame_nrs)


num_vids = 0
for scan_idx, scan in enumerate(dataset.scan_list):

    this_sp_dict_array = scan.get_measurement_acquisition(
        planes=planes, min_seg_len=min_seg_len, verbose=0)

    selection = pdata.LiveScan(scan)
    gaze = pdata.Gaze(selection)
    gaze_proc = dict(gaze.gaze_proc)

    for sp_dict in this_sp_dict_array:
        num_vids += 1
        if num_vids == 40:
            raise ValueError()
        # segment = sp_dict['live_b_mode_seg']
        segment = [
            sp_dict['sp_live_seg'][1] - seg_len, sp_dict['sp_live_seg'][1]]
        print(f"{scan.scan_id}    {segment[0]} - {segment[1]}")

        this_dataset = DatasetWrapper(scan, segment, frame_modulo)
        this_dataloader = torch.utils.data.DataLoader(
            this_dataset, batch_size=batch_size, num_workers=num_workers,
            collate_fn=collate_fn)

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        res = dataset.out_res
        video_folder = scan.local_data_dir / "attention_videos"
        video_folder.mkdir(exist_ok=True, parents=True)
        video_file = video_folder /\
               f"{scan.scan_id}_frames_{segment[0]:06d}-{segment[1]:06d}"\
               f"_{sp_dict['annotation']}"\
               f"_{model_id.replace(os.path.sep, '-')}.avi"
        # if train.saliency and video_file.exists():
        #     print('Skipping.')
        #     continue
        vid = cv2.VideoWriter(
            str(video_file), fourcc,
            30,
            scan.res, True)

        prev_pred = None
        prev_frame_nr = None
        video_frame_nr = this_dataset.frame_nrs[0]
        for batch_idx, sample in enumerate(this_dataloader):
            batch, frame_nrs = sample

            batch = batch.float().requires_grad_(False).to(train.device)
            with torch.no_grad():
                if train.saliency:
                    output = train.model(batch)
                else:
                    output = train.model.features(batch)
                    output = train.model.adaptation(output)

            output = train.to_numpy(output)
            for frame_nr, this_output in zip(frame_nrs, output):

                if train.saliency:
                    pred_map = this_output
                    pred_map = pred_map[0, :, :]
                    pred_map = np.exp(pred_map)
                    pred_map = cv2.resize(pred_map, scan.crop_res,
                                          interpolation=cv2.INTER_CUBIC)
                    pred_map = rescale_np(pred_map)

                    while video_frame_nr <= frame_nr:
                        frame = scan.get_frame(
                            video_frame_nr, rm_date=True, rm_clipboard=True)
                        bbox = scan.get_bbox('image', frame_nr)

                        if video_frame_nr < frame_nr:
                            this_pred_map = prev_pred + (video_frame_nr - prev_frame_nr)/\
                                       (frame_nr - prev_frame_nr) * (pred_map - prev_pred)

                        else:
                            this_pred_map = pred_map
                            prev_pred = pred_map.copy()
                            prev_frame_nr = frame_nr

                        crop = frame[bbox[1]: bbox[3], bbox[0]: bbox[2], ::-1]
                        frame[bbox[1]: bbox[3], bbox[0]: bbox[2], :] =\
                            overlay_heatmap(crop, this_pred_map, alpha=0.7,
                                               alpa_power=1)[:,:,::-1]

                        if video_frame_nr in gaze_proc:
                            gaze_point = gaze_proc[video_frame_nr]
                            gaze_point = np.array(
                                [p + b for p, b in zip(gaze_point, bbox)])
                            frame = cv2.drawMarker(
                                frame, tuple(gaze_point.astype(np.uint16)),
                                (100, 255, 100), cv2.MARKER_CROSS, 21, 2)

                        vid.write(frame)
                        video_frame_nr += 1

                else:
                    # TODO: Make argmax optional.
                    # TODO: Use maximum from saliency prediction?
                    # pred_point = this_output
                    # pred_point = pred_point * scan.crop_res[0] /\
                    #     train.datasets['val'].out_res[0]

                    pred_point = np.array(np.unravel_index(
                        np.argmax(this_output[0,:,:]),
                        this_output.shape[1:])[::-1])
                    out_res = np.array(train.model.out_res)
                    factor = scan.crop_res[0] / out_res[0]
                    pred_point = 0.5 * factor + factor * pred_point

                    bbox = scan.get_bbox('image', frame_nr)
                    pred_point = pred_point + bbox[:2]

                    while video_frame_nr <= frame_nr:
                        frame = scan.get_frame(
                            video_frame_nr, rm_date=True, rm_clipboard=True)

                        if video_frame_nr < frame_nr:
                            this_pred_point = prev_pred + (video_frame_nr - prev_frame_nr)/\
                                       (frame_nr - prev_frame_nr) * (pred_point - prev_pred)

                        else:
                            this_pred_point = pred_point
                            prev_pred = pred_point.copy()
                            prev_frame_nr = frame_nr

                        frame = cv2.drawMarker(
                            frame, tuple(this_pred_point.astype(np.uint16)),
                            (100, 255, 100), cv2.MARKER_CROSS, 21, 2)

                        vid.write(frame)
                        video_frame_nr += 1

        vid.release()



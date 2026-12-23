#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from AresGW model 1, https://github.com/vivinousi/gw-detection-deep-learning
# (Nousi et al. 2023, Phys. Rev. D 108, 024022), Apache-2.0:
#   whiten_on_cpu()       <- modules/whiten.py, CropWhitenNet.forward (test branch)
#   get_triggers_split()  <- utils/eval_utils.py, get_triggers
#   constants in main()   <- test.py
# Changes: model split across devices (whitening on CPU in float64, DAIN + ResNet on
# --device); correct default weights path. Upstream modules are imported, not copied.
"""AresGW model 1 inference with a CPU/GPU split, for Apple Silicon (MPS).

Upstream `test.py` only knows CUDA or CPU. Its whitening layer works in float64,
which Apple's GPU (MPS) does not support. This wrapper keeps upstream numerics
exactly where they matter:

  CPU, float64 : PSD estimation + whitening + crop   (upstream Whiten, unchanged)
  GPU, float32 : DAIN normalisation + ResNet-54       (upstream modules, unchanged)

Every inference parameter is copied from upstream test.py (step 5.1 s, slice
6.25 s, trigger threshold 0.5, cluster threshold 0.35, var 0.5, batch 32,
whiten=False in the slicer, +0.125 s trigger offset). Nothing in the upstream
repo is modified; its modules are imported from --ares-dir.

Unlike upstream test.py, --weights defaults correctly to AresGW model 1
(trained_models/improved_d4_model/weights.pt); upstream's default raises
UnboundLocalError.

Usage:
  python aresgw_infer.py INPUT.hdf OUTPUT.hdf --device mps
  python aresgw_infer.py INPUT.hdf OUTPUT.hdf --device cpu   # reference path
"""
import argparse
import logging
import os
import sys
import time

import h5py
import torch
from torch.nn import functional as F
from tqdm import tqdm

# upstream test.py constants
STEP_SIZE = 5.1
SLICE_DUR = 6.25
TRIGGER_THRESHOLD = 0.5
CLUSTER_THRESHOLD = 0.35
VAR = 0.5
BATCH_SIZE = 32
SAMPLE_RATE = 2048


def whiten_on_cpu(cwn, x):
    """Upstream CropWhitenNet.forward (deploy/test branch), whitening part only.

    x: (batch, 2, samples) float32 on CPU. Returns whitened, cropped segments
    (n_segments, 2, 2048) float32 on CPU and the per-segment added times.
    """
    segments_wh = []
    n_batch = x.size(0)
    slice_len = x.size(2)
    c = x.size(1)
    with torch.no_grad():
        for sample in x:
            cwn.whiten.initialize(sample)
            sample = sample.unsqueeze(0).unsqueeze(2)
            x_segments = F.unfold(sample, kernel_size=(1, 2560), stride=(1, 204)).contiguous()
            n = sample.size(0)
            l = x_segments.size(2)
            x_segments = x_segments.view(n, c, -1, l).permute(3, 1, 2, 0).squeeze_(3)
            segments_wh.append(cwn.whiten(x_segments)[:, :, 256:-256])
    segments_wh = torch.cat(segments_wh)
    added_time = torch.arange(0, slice_len / 2048. - 1.25 + cwn.step, cwn.step).repeat(n_batch)
    return segments_wh, added_time


def get_triggers_split(cwn, inputfile, device, num_workers=8, verbose=True):
    """Upstream utils.eval_utils.get_triggers, with the model split across devices."""
    from utils.eval_utils import TorchSlicer

    cwn.to(dtype=torch.float32)
    cwn.whiten.to('cpu')            # float64 whitening stays on CPU
    cwn.norm.to(device)             # DAIN
    cwn.net.to(device)              # ResNet-54
    triggers = []
    with h5py.File(inputfile, 'r') as infile:
        slicer = TorchSlicer(infile, step_size=STEP_SIZE, whiten=False,
                             slice_length=int(SLICE_DUR * SAMPLE_RATE))
        loader = torch.utils.data.DataLoader(slicer, batch_size=BATCH_SIZE, shuffle=False,
                                             num_workers=num_workers, pin_memory=False)
        it = tqdm(loader, desc="Iterating over dataset") if verbose else loader
        for slice_batch, slice_times in it:
            with torch.no_grad():
                seg, added = whiten_on_cpu(cwn, slice_batch)
                seg = seg.to(device)
                out = cwn.net(cwn.norm(seg))[:, 0].float().cpu()
            bools = out > TRIGGER_THRESHOLD
            n_slices = added.size(0) // slice_batch.size(0)
            times = slice_times.repeat_interleave(n_slices) + added
            for t, b, v in zip(times, bools, out):
                if b.item():
                    triggers.append([t.item() + 0.125, v.item()])
    logging.info("A total of %i slices have exceeded the threshold of %f.",
                 len(triggers), TRIGGER_THRESHOLD)
    return triggers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputfile')
    p.add_argument('outputfile')
    p.add_argument('--ares-dir', default='/Volumes/Machine Learning/ligo/repos/gw-detection-deep-learning')
    p.add_argument('--weights', default=None,
                   help='default: <ares-dir>/trained_models/improved_d4_model/weights.pt (AresGW model 1)')
    p.add_argument('--device', default='mps', choices=['mps', 'cpu', 'cuda:0'])
    p.add_argument('--num-workers', type=int, default=8)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    ares = os.path.abspath(args.ares_dir)
    sys.path.insert(0, ares)
    from utils.eval_utils import get_clusters
    from modules.dain import DAIN_Layer
    from modules.whiten import CropWhitenNet
    from modules.resnet import ResNet54Double

    weights = args.weights or os.path.join(ares, 'trained_models/improved_d4_model/weights.pt')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        sys.exit('MPS requested but not available')

    cwn = CropWhitenNet(ResNet54Double(), DAIN_Layer(input_dim=2))
    cwn.deploy = True
    cwn.load_state_dict(torch.load(weights, map_location='cpu'))
    cwn.eval()
    logging.info("weights %s | device %s | torch %s", weights, args.device, torch.__version__)

    t0 = time.time()
    triggers = get_triggers_split(cwn, args.inputfile, args.device, num_workers=args.num_workers)
    times, stat, var = get_clusters(triggers, CLUSTER_THRESHOLD, var=VAR)
    with h5py.File(args.outputfile, 'w') as f:
        f.create_dataset('time', data=times)
        f.create_dataset('stat', data=stat)
        f.create_dataset('var', data=var)
    logging.info("saved %d clustered triggers to %s in %.1f s", len(times), args.outputfile, time.time() - t0)


if __name__ == '__main__':
    main()

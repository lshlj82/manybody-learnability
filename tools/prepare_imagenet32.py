#!/usr/bin/env python3
"""A small ImageNet at 32x32 pixels in the file format of CIFAR-10, for the image analyses of the paper
(tools/ho_content_cifar.py reads it through the environment variable CIFAR10_DIR).

    <dst>/data_batch_1 ... data_batch_5    training images: pickles with b'data' (uint8, N x 3072, RGB planes) and b'labels'
    <dst>/test_batch                       test images, from the validation set
    <dst>/stats.json                       name, classes (WordNet ids or original labels), per-channel mean and SD

By default 100 classes, 500 training and 50 test images per class: 50,000 and 5,000 images, the size of the
CIFAR-10 training set, so that the sweeps use the same sample sizes. The classes and the images are drawn with a
fixed seed. Two sources:

  folders   a prepared ImageNet (tools/prepare_imagenet.py): <src>/train/<wnid>/*.JPEG and <src>/val/<wnid>/*.JPEG.
            Each image is cropped to its central square and reduced to 32x32 by area averaging.

      python tools/prepare_imagenet32.py folders --src /data/imagenet --dst pycls/datasets/data/imagenet32

  batches   the downsampled ImageNet 32x32 of image-net.org (Chrabaszcz et al.): <src>/train_data_batch_1 ... 10 and
            <src>/val_data, pickles with 'data' and 'labels' (1 ... 1000).

      python tools/prepare_imagenet32.py batches --src /data/Imagenet32 --dst pycls/datasets/data/imagenet32
"""
import argparse
import json
import os
import pickle

import numpy as np


def from_folders(a, rng):
    from PIL import Image
    wnids = sorted(d for d in os.listdir(os.path.join(a.src, 'train')) if os.path.isdir(os.path.join(a.src, 'train', d)))
    classes = sorted(rng.choice(wnids, a.classes, replace=False).tolist())

    def load(path):
        im = Image.open(path).convert('RGB')
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((32, 32), Image.BOX)
        return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).reshape(-1)      # RGB planes, as CIFAR-10

    def split(name, per_class):
        X, y = [], []
        for c, w in enumerate(classes):
            files = sorted(os.listdir(os.path.join(a.src, name, w)))
            assert len(files) >= per_class, '{}/{}: {} images, {} needed'.format(name, w, len(files), per_class)
            for f in sorted(rng.choice(files, per_class, replace=False).tolist()):
                X.append(load(os.path.join(a.src, name, w, f)))
                y.append(c)
            print('{} {:3d}/{} {}'.format(name, c + 1, len(classes), w), flush=True)
        return np.stack(X), np.array(y)
    return classes, split('train', a.train_per_class), split('val', a.test_per_class)


def from_batches(a, rng):
    def read(name):
        with open(os.path.join(a.src, name), 'rb') as fh:
            d = pickle.load(fh, encoding='latin1')
        return np.asarray(d['data'], dtype=np.uint8), np.asarray(d['labels']) - 1
    parts = [read('train_data_batch_%d' % i) for i in range(1, 11)]
    Xtr, ytr = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    Xva, yva = read('val_data')
    classes = sorted(rng.choice(1000, a.classes, replace=False).tolist())

    def pick(X, y, per_class):
        idx = []
        for c in classes:
            i = np.flatnonzero(y == c)
            assert len(i) >= per_class, 'class {}: {} images, {} needed'.format(c, len(i), per_class)
            idx.append(np.sort(rng.choice(i, per_class, replace=False)))
        idx = np.concatenate(idx)
        return X[idx], np.repeat(np.arange(len(classes)), per_class)
    return [int(c) + 1 for c in classes], pick(Xtr, ytr, a.train_per_class), pick(Xva, yva, a.test_per_class)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', choices=['folders', 'batches'])
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--classes', type=int, default=100)
    ap.add_argument('--train-per-class', type=int, default=500)
    ap.add_argument('--test-per-class', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    classes, (Xtr, ytr), (Xte, yte) = (from_folders if a.source == 'folders' else from_batches)(a, rng)
    perm = rng.permutation(len(Xtr))                     # the classes are mixed over the five batches
    Xtr, ytr = Xtr[perm], ytr[perm]
    os.makedirs(a.dst, exist_ok=True)
    for i, (X, y) in enumerate(zip(np.array_split(Xtr, 5), np.array_split(ytr, 5)), 1):
        with open(os.path.join(a.dst, 'data_batch_%d' % i), 'wb') as fh:
            pickle.dump({b'data': X, b'labels': y.tolist()}, fh)
    with open(os.path.join(a.dst, 'test_batch'), 'wb') as fh:
        pickle.dump({b'data': Xte, b'labels': yte.tolist()}, fh)
    x = Xtr.reshape(-1, 3, 1024).astype(np.float64)
    stats = dict(name='imagenet32', source=a.source, seed=a.seed, num_classes=len(classes), classes=classes,
                 n_train=int(len(Xtr)), n_test=int(len(Xte)),
                 mean=[round(float(v), 2) for v in x.mean((0, 2))], sd=[round(float(v), 2) for v in x.std((0, 2))])
    with open(os.path.join(a.dst, 'stats.json'), 'w') as fh:
        json.dump(stats, fh, indent=1)
    print('wrote {}: {} training and {} test images, {} classes; mean {}, SD {}'.format(
        a.dst, len(Xtr), len(Xte), len(classes), stats['mean'], stats['sd']))


if __name__ == '__main__':
    main()

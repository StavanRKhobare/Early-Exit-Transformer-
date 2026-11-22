#!/usr/bin/env bash
# Re-download the transfer datasets used by the rethink study (raw images can be deleted once feats2_*/feats_* are cached).
# Usage: bash scripts/lattice/download_data.sh flowers cifar100 dtd inv2     (run from the repo root)
# Then: extract.py flowers (or extract2.py cifar100 dtd; extract2.py inv2 --lens), probes2.py <ds>.
set -euo pipefail
for ds in "$@"; do
  case $ds in
    flowers) mkdir -p data/raw/flowers102 && cd data/raw/flowers102
             until curl -sSfL --retry 5 --connect-timeout 30 -C - -o 102flowers.tgz https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz; do sleep 5; done
             for f in imagelabels.mat setid.mat; do curl -sSfL --retry 5 -o $f https://www.robots.ox.ac.uk/~vgg/data/flowers/102/$f; done
             tar xzf 102flowers.tgz && rm 102flowers.tgz; cd - >/dev/null ;;
    cifar100) mkdir -p data/raw/cifar100 && curl -sSfL --retry 5 https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz | tar xz -C data/raw/cifar100 ;;
    dtd)     mkdir -p data/raw/dtd && curl -sSfL --retry 5 https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz | tar xz -C data/raw/dtd ;;
    inv2)    # ImageNet-V2 matched-frequency (1.26 GB; plain tar despite the .tar.gz name)
             mkdir -p data/raw/imagenetv2 && curl -sSfL --retry 5 https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz | tar x -C data/raw/imagenetv2 ;;
    *) echo "unknown dataset $ds"; exit 1 ;;
  esac
  echo "$ds OK"
done

#!/usr/bin/env bash
# Downloads ESC-50 (about 650 MB) and CIFAR-10 as image files (about 55 MB).
set -euo pipefail
mkdir -p data && cd data
curl -L -o esc50.zip https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master
curl -L -o cifar10.zip https://codeload.github.com/YoongiKim/CIFAR-10-images/zip/refs/heads/master
unzip -q esc50.zip && unzip -q cifar10.zip
rm esc50.zip cifar10.zip

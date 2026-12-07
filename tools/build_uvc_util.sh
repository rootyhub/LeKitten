#!/bin/sh
# Builds uvc-util (https://github.com/jtfrey/uvc-util, MIT licence): a small macOS tool that changes
# a USB camera's own settings (gain, gamma, exposure). LeKitten uses it to adjust the cameras to the
# room's light. Needs Apple's command line tools (xcode-select --install). Output: tools/bin/uvc-util
set -e
cd "$(dirname "$0")"
tmp=$(mktemp -d)
curl -sL https://github.com/jtfrey/uvc-util/archive/refs/heads/master.tar.gz | tar xz -C "$tmp"
mkdir -p bin
clang -o bin/uvc-util -framework IOKit -framework Foundation "$tmp"/uvc-util-master/src/*.m
rm -rf "$tmp"
echo "Built tools/bin/uvc-util"

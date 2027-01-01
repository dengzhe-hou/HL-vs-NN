#!/bin/bash
# Download the original datasets into data/. Run from the package root. Each dataset keeps its own terms.
set -eu
mkdir -p data/raw
get() { [ -f "$1" ] || { curl --fail --location "$2" -o "$1.partial" && mv "$1.partial" "$1"; }; }
get data/raw/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
get data/raw/cifar-100-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
get data/covtype.data.gz https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz
get data/train.csv https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv
get data/test.csv https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv
get data/speech.tar.gz https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz
for d in cifar-10 cifar-100; do tar -xzf data/raw/$d-python.tar.gz -C data/raw; done

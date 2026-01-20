#!/bin/bash

PYTHON="/home/fuyuajin/miniforge3/envs/pytorch-env/bin/python"
$PYTHON ./bw_test.py run --stream-elements 16384 --load-iterations 100 --num-repeat 150000


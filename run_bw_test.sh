#!/bin/bash

PYTHON="/home/fuyuajin/miniforge3/envs/pytorch-env/bin/python"
HIP_VISIBLE_DEVICES=0 $PYTHON ./bw_test.py run --num-cu 304 --grid-multiplier 4 --stream-elements 16384 --load-iterations 100 --num-repeat 200000


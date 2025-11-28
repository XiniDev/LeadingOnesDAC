#!/bin/bash

. /mnt/lustre/indy2lfs/work/sc122/sc122/nttd-sc122/setup-conda.sh

# run a command in cmds.txt
id=$1
eval $(sed "${id}q;d" cmds.txt)

#!/usr/bin/env bash
set -euo pipefail

DIR="/data2/huangxiangyun/project/icl/exp_d/d7_b/scripts"
bash "$DIR/run_pretrain_priority_gpu6.sh"
bash "$DIR/run_post_priority_gpu6.sh"
bash "$DIR/run_compact_gpu6.sh"

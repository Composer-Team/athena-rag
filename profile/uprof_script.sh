#!/bin/bash

# Licensed to the LF AI & Data foundation under one
# or more contributor license agreements. See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership. The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# source /home/huxianfeng/miniconda3/etc/profile.d/conda.sh

# # Activate the 'milvus' Conda environment
# conda activate milvus

MILVUS_PID=$(pgrep -f "milvus run standalone" | tail -n 1)

if [[ -n "$MILVUS_PID" ]]; then
    echo "Milvus started with PID: $MILVUS_PID"
else
    echo "Failed to start Milvus."
    exit 1
fi

echo "Attaching AMD uProf to process $MILVUS_PID..."
ps aux | grep milvus
# sudo /opt/AMDuProf_5.0-1479/bin/AMDuProfCLI collect -g -p $MILVUS_PID -d 10 -o $1
sudo /opt/AMDuProf_5.0-1479/bin/AMDuProfPcm -r -a -s -d 20 -t 100 --msr -m memory,ipc,l3,l2,l1,fp -o $1 &
# collect -p $MILVUS_PID -g --call-graph-size 1024 -o test
# sudo perf record -F 99 -p $MILVUS_PID --call-graph dwarf &
# sudo perf record -F 200 -p $MILVUS_PID -g -o q_100_2000_4.perf &
# Run the Python script
# echo "Running Python script..."
# echo "index"
# python /home/huxianfeng/milvus/benchmark/search_inseq.py
# sudo /home/huxianfeng/milvus/scripts/stop.sh
# ps aux | grep perf

# sleep 2

# sudo perf script -i q_100_2000_4.perf > out.perf
# ./FlameGraph/stackcollapse-perf.pl out.perf > out.folded
# ./FlameGraph/flamegraph.pl out.folded > q_100_2000_4.svg

# sudo /home/huxianfeng/milvus/scripts/start_standalone.sh

# /home/huxianfeng/milvus/AMDuProf_Linux_x64_5.0.1479/bin/AMDuProfCLI collect -p $MILVUS_PID -o queryrunning &
# python /home/huxianfeng/milvus/benchmark/search_inseq.py
# # python /home/huxianfeng/milvus/benchmark/run_benchmark.py
#!/bin/bash

source .venv/bin/bash

bash /nethome/ajdsouza/vllm_server/rename_gpus.sh

bash train.sh
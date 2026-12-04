#!/usr/bin/env python3
"""Configure the exact teacher precision flags, then use native TF serving.

Arguments after this script are the pinned `transformers serve` arguments.
It supplies no HTTP, model registry, loading or generation implementation.
The small bootstrap is required because the native CLI has no flags for the
process-global PyTorch reduction settings used by capture_reference.py.
"""

import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch
import transformers
from transformers.cli.transformers import main
from transformers.models.hy_v3.modeling_hy_v3 import HYV3ForCausalLM


if transformers.__version__ != "5.23.0" or torch.__version__ != "2.13.0+rocm10.1.0":
    raise SystemExit("Use the pinned Transformers 5.23.0 / Torch 2.13.0+rocm10.1.0 reference closure")
source = Path(inspect.getfile(HYV3ForCausalLM))
if hashlib.sha256(source.read_bytes()).hexdigest() != "be3ad5370ee840e56c1943331f223403eb9bc89f67d959481b59e03834dddfc8":
    raise SystemExit("The installed HYV3 source differs from the independent teacher")
torch.manual_seed(0)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.preferred_blas_library("cublaslt")
print(json.dumps({
    "reference_backend": {
        "preferred_blas_library": str(torch.backends.cuda.preferred_blas_library()),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cpu_threads": torch.get_num_threads(),
    }}), file=sys.stderr)
sys.argv.insert(1, "serve")
main()

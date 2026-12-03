# Inkling 2 Small TFQ3 on four DGX Sparks

Serve Inkling-2-Small-TFQ3-4bit (the default) or Inkling-2-Small-Derisked-TFQ3-4bit with TensorFold on four 128 GB DGX Sparks connected as a switchless ring. Both use the same image and serve one model at a time on port **8888**. The recipe uses four ranks, one greedy text session, thinking, the bundled DSpark MTP drafter with up to seven proposals, BF16 KV and a 1,048,576-token window shared by prompt and response. Each container has a 112 GiB memory limit with swap disabled.

The default model was tested on TensorFold 1.3.8 using the official ring at MTU 1500. An offline start and a full stop and restart both reproduced all 633 reference tokens from 1.3.7 and accepted 350 of 477 MTP proposals. Generation reached 24.86 and 24.90 tokens/s. A cold 8,008-token prompt took 8.34 seconds on each start, compared with 8.58 and 8.35 seconds on 1.3.7. The configured context was 1,048,576 tokens. The longest prompt in this release check was 8,008 tokens.

## Requirements

- A configured four-node ring with the head first in the cluster order. The launcher reads the `.env` produced by NVIDIA's manual setup, including the management addresses, RoCE interfaces and ring links. The default path on the head is `~/llm/spark-vllm-docker/.env`. Pass `--ring-env /path/to/.env` to use another location. [NVIDIA manual ring setup](https://build.nvidia.com/spark/connect-multiple-sparks/advance)
- Docker with the NVIDIA Container Toolkit and GPU access on all ranks, Docker Buildx on the head, and noninteractive SSH with trusted host keys for the configured nodes and the adjacent hops. Each Spark needs at least 100 GiB of available memory at startup. The launcher uses the existing links and performs read-only fabric checks.
- Python 3.10 or newer and the `libxxhash0` system library on each Spark. The source rank needs the Hugging Face `hf` CLI or the `huggingface_hub` Python package if it must download weights. Workers receive missing files over the ring. A fully populated source cache supports offline setup.
- Run the commands below in the root of this checkout on the head. Workers use the same checkout path relative to their login home by default. Only the preparation helper has to be copied there, which the launcher handles.

## Build and start

```sh
docker build --platform linux/arm64 -t inkling-small-tfq3:1.3.8-stock-ring .
./start.sh --plan
./start.sh
```

The build compiles the pinned native adapter for GB10 with CUDA 13.0.88 and Zig 0.17.0 and records the SHA-256 of the seven verified embedded GPU images. The pinned NVIDIA runtime supplies cuBLAS 13.6 and stock NCCL 2.30.7. The launcher uses all four RoCE interfaces per Spark, both rails per cable and four NCCL channels. NCCL establishes connections as the model uses them. [Four-node ring networking](https://github.com/eugr/spark-vllm-docker/blob/11b6375c83c279d9da46d8bca5e3888294ff2607/docs/NETWORKING.md#L1017-L1047)

The first start distributes the built image, verifies the weights, prepares the rank views, provisions a private shared key for rank monitoring and waits for the model to become ready. Allow several minutes for the source rank's first file verification and for loading. Later starts reuse verified assets. The rank key is an internal cluster credential. Access to the inference API should be limited to the intended network or your authenticated gateway.

```sh
./status.sh
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Small-TFQ3-4bit","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":512}'
./stop.sh
```

Clients elsewhere on the management network can use the head's address in place of `127.0.0.1`. To prepare weights in advance, run `./start.sh --prepare-only`. Use `./start.sh --distribute-image` to copy only the image. Add `--offline` to require existing cached weights. Set `INKLING_REMOTE_DIR` if workers need another checkout path, or `INKLING_SSH_USER` and `INKLING_SSH_KEY` if the head needs explicit SSH credentials.

## Switching models

From this recipe directory on the head, stop the active model and start the one you want. These examples use weights already cached on the cluster.

```sh
# Switch to Derisked
./stop.sh && ./start.sh --model derisked --offline

# Switch back to the default model
./stop.sh && ./start.sh --offline
```

`./status.sh` reports the active model. Use the ID returned by `/v1/models` in chat requests. For Derisked this is `Inkling-2-Small-Derisked-TFQ3-4bit`. You can inspect either launch with `--plan`.

## Model storage

The default model pins [Hub revision 3b962683](https://huggingface.co/aakaashj/Inkling-2-Small-TFQ3-4bit/tree/3b962683178e8b6dddcf8fb9f6876c4544c27550). Both variants use the standard Hugging Face cache and honor `HF_HUB_CACHE` and `HF_HOME` on each node.

Derisked shares the default model’s expert layers, tokenizer and MTP files. Its only distinct weight file is a 4.27 GB dense shard. Setup reuses verified files from either model in the shared cache, including files cached under the former Derisked repository name. It downloads missing files from the selected model’s pinned revision. Keeping both variants adds 4.27 GB of weights per Spark. [Derisked Hub revision 3f712d11](https://huggingface.co/aakaashj/Inkling-2-Small-Derisked-TFQ3-4bit/tree/3f712d11fd95755d3a10c2f9efc765535183d8e8)

| Node | Disk space for weights on a fresh installation (decimal GB) |
|---|---:|
| Source rank | 311.13 GB in the Hub cache, including 293.61 GB of expert weights |
| Each other rank | 17.52 GB of shared model assets in its cache plus 73.40 GB for its expert slices |

Each rank serves 96 of the 384 experts in each of 48 layers and reads the shared tensors locally. The launcher checks all four caches before fetching shared files. Each missing shared file is downloaded once and routed to the ranks that need it. If a worker already has the full published expert layers, the runtime reads its portion directly. Otherwise setup writes the missing rank-specific expert slices under `view/` and links the rest to the cache. Container images and build cache use additional disk space. The source rank is selected from the existing quant caches. To choose it explicitly, supply `--source-rank 0` through `--source-rank 3`. Rank 0 is the head.

## Source and scope

The image applies the Inkling Small TFQ3 adapter to [TensorFold 1.3.8](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8) at commit `fb00ac31e4823c7370006a51f60b2727c997a205`. The release supplies rank authentication. Docker verifies the adapter patch, Zig archive and the stock runtime's NCCL library against their pinned digests. This recipe targets four GB10 GPUs on the manual ring and a single text session.

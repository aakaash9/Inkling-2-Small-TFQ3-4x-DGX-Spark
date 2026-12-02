FROM nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:2396393dc8a031a6faf810894ec8e40c8d80e2a1177cfda0c2bf81acac9aa240 AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils python3 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz -o /tmp/zig.tar.xz \
    && echo '9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz' | sha256sum -c - \
    && mkdir /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
WORKDIR /src
RUN git init -q && git remote add origin https://github.com/ashhart/TensorFold.git \
    && git fetch --depth=1 origin 043ee2bf6029e44501723f7628ac29c28359f645 \
    && git checkout --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = 043ee2bf6029e44501723f7628ac29c28359f645
COPY native-adapter.patch /tmp/inkling.patch
COPY rank-watch.patch /tmp/rank-watch.patch
RUN echo 'ea340a52fa0e14a06d8c0e51ebda6b2233158c1184b6c6e32f4073036781a1c3  /tmp/inkling.patch' | sha256sum -c - \
    && git apply --check /tmp/inkling.patch && git apply /tmp/inkling.patch \
    && echo 'f129117c363940b489a3f53cfd5c235314131b84ab1c1d3e219c8a2dbd229eea  /tmp/rank-watch.patch' | sha256sum -c - \
    && git apply --check /tmp/rank-watch.patch && git apply /tmp/rank-watch.patch \
    && /usr/local/cuda/bin/nvcc --version | grep -F 'V13.0.88' \
    && /opt/zig/zig test zig/src/families/inkling2_small/attention_staged.zig \
    && /opt/zig/zig build test-inkling2-small-host check-native-cuda-host test-runtime-host -Dfixed-cpu -j4 --summary failures \
    && /opt/zig/zig build -Dgpu=spark -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dversion=1.3.7 --prefix /out -j4 --summary failures
# Check the actual code embedded in the native server. Host ELF metadata can vary
# with the build directory even when every relevant GPU image is identical.
RUN python3 - <<'PY'
import hashlib
from pathlib import Path

expected = {
    "inkling2_small": "fb234aa872d4d065c4d9f73bbfc7b6fab51e1d97ecb77cb70dbd1e3b4d259f89",
    "inkling2_small_draft": "03892c28fe8a4d489e0604d7561b1270a0985d8206d94326e77a07086449b523",
    "inkling2_small_verify": "5ca8dd684e93cfb37e05e550f8f8807410cd17d59b4595ce6b5524272f5f5c4c",
    "inkling2_small_prompt": "5dd0aa9e2dbd0ccff15716e6cf0da6cf25857729868c918eedb3c6d848c0863d",
    "tfq3": "7e79f5c9fa0db8a02f7284561cef71b5fabe1ac495b810ff4d7b48be324634b4",
    "tfq3_moe": "ad1cac1015c7cf2de82e0e2cbc3f911b216bf0e3659c26f9e48039f0109680ef",
    "experts": "3b1a0017b4a108b82536de2ea6432ba32d239cb6cbd2e993d80b2ecabcb82249",
}
server = Path("/out/native/bin/tensorfold-native").read_bytes()
for name, want in expected.items():
    for path in Path(".zig-cache/o").glob("*/" + name + ".fatbin"):
        image = path.read_bytes()
        if hashlib.sha256(image).hexdigest() == want and server.count(image) == 1:
            break
    else:
        raise SystemExit("Missing or changed embedded GPU image: " + name)
PY

FROM nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:585155539dd4ff2ab653ee59d812aae81a9406a5804596d516c06e3a5719eb26
LABEL org.opencontainers.image.revision="043ee2bf6029e44501723f7628ac29c28359f645" \
      io.tensorfold.inkling.patch="ea340a52fa0e14a06d8c0e51ebda6b2233158c1184b6c6e32f4073036781a1c3" \
      io.tensorfold.inkling.rank-watch="f129117c363940b489a3f53cfd5c235314131b84ab1c1d3e219c8a2dbd229eea" \
      io.tensorfold.inkling.nccl-sha256="fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0"
RUN apt-get update && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/native/bin/tensorfold-native /opt/inkling/tensorfold
COPY --from=build /src/LICENSE /src/NOTICE /src/NOTICE.inkling2-small /src/THIRD_PARTY_NOTICES.md /usr/share/doc/tensorfold/
COPY --from=build /src/LICENSES/ /usr/share/doc/tensorfold/LICENSES/
RUN echo 'fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0  /usr/lib/aarch64-linux-gnu/libnccl.so.2' | sha256sum -c -
ENTRYPOINT ["/opt/inkling/tensorfold"]

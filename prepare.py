#!/usr/bin/env python3
"""Prepare native tensor-parallel views from the published Inkling quant."""
import argparse
import ctypes
import ctypes.util
import errno
import fcntl
import hashlib
import json
import mmap
import os
import re
import stat
import shutil
import struct
import subprocess
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

REPO = "aakaashj/Inkling-2-Small-TFQ3-4bit"
REVISION = "3b962683178e8b6dddcf8fb9f6876c4544c27550"
VIEW = Path(__file__).resolve().parent / "view"
DENSE_SHARD = "dense-source/model-00002-of-00004.safetensors"
DERISKED_REPO = "aakaashj/Inkling-2-Small-Derisked-TFQ3-4bit"
DERISKED_REVISION = "3f712d11fd95755d3a10c2f9efc765535183d8e8"
PREVIOUS_DERISKED_REPO = "aakaashj/Inkling-2-Small-Derisked-TFQ-Balanced"
PREVIOUS_DERISKED_REVISION = "9f89523f058793c2108cd44b191368aa93f50e29"
DERISKED_SHA = "eb56a011c4e2ab425db9f691dccd376e9a1fe7cc73c32b07a10967c6e46d47f1"
MODEL = "normal"
WORLD, EXPERTS, HIDDEN, INTER = 4, 384, 4608, 2304
COUNT = EXPERTS // WORLD
WORDS, SCALES = HIDDEN * INTER // 8, HIDDEN * INTER // 16384
HEADER, META = struct.Struct("<8I10Q32s"), struct.Struct("<IIQQQIIIfffII")
ALIGN, CHUNK = 16384, 8 << 20
# Pinned Hub objects: LFS SHA-256, or Git blob SHA-1 for small Git files.
COMMON = {
    "auxiliary/config.json": (2775, "63e9a9971862337e2dfc14e124b4497dc712c405"),
    "auxiliary/dspark-fold.safetensors": (103326664, "c4f4409dc15370e7fd62dcc8cf78321120a178c0a38c903d12eebf6ba02f122c"),
    "auxiliary/mtp.safetensors": (3423429800, "3b265640ec84ba66e928a2844c4c022c94be731336b0f63755a20a247bfd2a36"),
    "chat_template.jinja": (6868, "cae99e08917fe3d9ff21551a7c9a835981c69032"),
    "checkpoint.json": (1658, "bb1fab8a5d9c0cb5d04461669ed5e23c07980560"),
    "config.json": (2775, "63e9a9971862337e2dfc14e124b4497dc712c405"),
    "dense-source/model-00001-of-00004.safetensors": (4255919992, "5001aa83fef75ba4d4eadcbc879a3e3d9c46887f1f3f3b6d613bab81e45302f0"),
    "dense-source/model-00002-of-00004.safetensors": (4267145888, "255562f2a15cbbf4a3f2d5b041f02ccbe00bcd4cea0ca5b7d1ccc7c843fdf3fd"),
    "dense-source/model-00003-of-00004.safetensors": (2934691408, "c4290b4b71eb3918a1177a32d8e37026a8fe8308ea9741d88da99ec9468ddfbd"),
    "dense-source/model-00004-of-00004.safetensors": (2508076152, "b239a03719defbddc1d4dbb027d624547ecbf164c8a124c0607a3900304e3b86"),
    "dense-source/model.safetensors.index.json": (120327, "8b755ed197084391c17be18aae1b5b1fd1e29d9d"),
    "generation_config.json": (55, "c5850e4f91769c35cca64603e54f60f1e8567de1"),
    "processor_config.json": (394, "b26765bfb2af51c902bc0222d1282075aff65466"),
    "pw_v3_tables.bin": (16384, "956c7abe5d400f302eaf8a2e9d0da50ee18f90d302de786cf6b2ec4905358bb7"),
    "special_tokens_map.json": (529, "e4fe9735b528be1c630eb832d655fc8c4c2c309f"),
    "tiktoken/tokenizer.model": (3386494, "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"),
    "tokenizer.json": (26178678, "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    "tokenizer_config.json": (13235, "abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa"),
}
LAYER_HASHES = (
    "8f543a604b66709155c7b3706e4968ccb9d9fb9b64863de7a6529bd0ae59e84a",
    "4b6f16c98da7f80f4c2cfcf0764227139039ce9758e9dbbe73bde37c986401b7",
    "141e9dbe237f16cc1403d5e721a8b21514dae6975df8b4928d5a6ccc5eef7bdf",
    "e693d1128ce695df4a9d0fd5b90745c14767b808331b0dd23e239662ba09edd5",
    "03cf95dea6d26edbf58002107272e5ca0728274bde2d764ea40ee8e0ca115ae6",
    "83f00a086f86bd77478e676276b5c7b84ff84807f1a91e57d722a05e926b1f53",
    "b5d1278e2b2cca8ee32e377cbb16f13aa9c542316a25bf64e543b93e858a434b",
    "a2b59eddcd1f224ad388f84ab3575912f1e8f19a5a4423208c919c62b3d69239",
    "4cc52029b3791bdaf2d6216d40ca783428a3ab84887c79ec1bccaeb7ae7d15c5",
    "8c1cef8ba40ee09db39b4c2b1fe541ad8e4be78646aeae69bd64430c2a613bc0",
    "95d9bbc1eee496630234c462b2e0cbbc2609c56d530e9606781669a2b24458fe",
    "b8220131037193bb7ea71a967cc249f5934f443c74904eb84b9055496bfdfbdf",
    "15ac026c9390d7b34125bc8bd89cac051fd84e850f0a3dbe39b35cf9f858ed05",
    "e6925276454d767a2d5e798653b9c370a934c7489da5b8c4563771daf2a44de7",
    "2090f34d686927f8951a7e9397db954b6f06997ba485d50873c1cb8ae804e203",
    "1e5e8d2b21d821dd54fa7a69583e5c20a3e78c631391e69fed9c50f76ec8caf2",
    "f2530f73fcd1c389df6b34379f7b3e241d0b8361404d790d7ac8669d2ac9d627",
    "76d3b8a20f91bcd0c8c0a1ab662af91f714ad94982ab0a00b89b64b5f2217726",
    "08a34fb43e19aeeca7ea5fcbe0de04296d562a6b8156bfacec84495b07085e8b",
    "015a6cfb6d7c4f698949bd3cd565977df7aaeeb113ed6e5580aff68219daa61a",
    "39b442884257cbdf3e1569857dd0e1fc3a82f1da0e6dc1237182d4dd57b7c132",
    "64de5374dff229f50f9ebc49611b5ae58f148656a948a394d1012f741e00dbad",
    "f49d8d544c6ff2e335b73d62901a15dcecaf8ff95b6bca5bee6a736c0bae3a34",
    "1c1dfc8fe71d2d349b5c1ce0ff98213553a61819176e7f48c7e02da22de85986",
    "8a4d66257e0c13d49a1c73eec1021abdf98cbed0004c681ffbc6d781f2e15aa1",
    "a212c7a94daffe57642a2388c7ea2f4413abf03bb96f8adae44183d566c5dfc8",
    "5db487167d8780237b2382cce7261827b2da09e3033e0422d47fcac63f578148",
    "ba95843d225722abe9d6f808042f56c5f1dad258a78053f646388134d62bcdc4",
    "b5df89cd23062fcf4442fa534f4b5e2d78a11659d808bf63fee5b6130f87b28a",
    "bf41cd12929d95103968b1c74e1d46f91fb373495a242e882fc2de8025ca71b3",
    "f12d6ccfeb131461069cffb50b8767b3c07862548992bbd4b6f5765c9f8fc097",
    "73be8d81e863cb3b4efb39e3f779c6a8211a87d40165ae31ca6b36b7c22c01a5",
    "feaa8f8643110de28e393ecb9ed9102adf44ee602041e1d7edcb37cc42379ae1",
    "43f77f850f88316fcfcaa2039135dade57b915457714398fa99869c6602b324c",
    "469140793b4a8e1a31a0c5453e0df15b8fa2e16837fddb7506f8ca30e179f9ee",
    "e3fca7f48191df92f0949439a29558f89c8aa40534af45ec42c247ab10025a1e",
    "c56c6f7a259d9c0398802d6991cf4d7f0ead128f9badd05c153159d9fb847c83",
    "811ce5a508243c4bd8301ba79fe1f33614735bcf36cc8911384441cc719e40f0",
    "6c93f232ce8d7155d882273a608d2c725dcd91b6e965cb9974ecda9266b56df6",
    "adbd0a9d7022318c8d4d9cecd740fe29bdb894895e1170d61937a5c2f46df298",
    "06302a4c61560e89c68b438c4921e6076f4d6b6216e6256a882819f97daaa41d",
    "1ccdac1e1e757b5289fb66ccd6cf223b5bd19be9c4ebd5d2194256d9684cfe99",
    "8fb05f8a3f20e21fd53d2a4aeb2b6f16acdd06aa8ad1970dbb3cd7395db8cc25",
    "6cee949017bab11b8f5241d3dd8663fb5d5d0c5bec1a318c6d6553ab9ee16df9",
    "93454523de624e14cbddf69d63e99594d06e203e4cd8113bf7aff01a99e752e7",
    "bd29fe7338ddcf6c5cc43d869b1fd0a5f2c6e180f3d5efa54556c0b7798f3d7e",
    "2c7fb4423a53a1e0b288e812d42e62a88276167006a8679b21ae70c685f02133",
    "3f981d9e9343d3c4f0f67392d44f239520c6fa75c8c886b4c81c39aa3767b49b",
)
LAYERS = {f"layer_{i:02d}.tffpw": (6116835328, digest) for i, digest in enumerate(LAYER_HASHES)}
# The local Hub namespace holds native rank slices from this source revision.
RANK_REPO = "local/Inkling-2-Small-TFQ3-4bit-EP4"
RANK_REVISION = hashlib.sha1(f"{REVISION}:tfq3-ep4-v1".encode()).hexdigest()
# SHA-256 of the native 96-expert slices, in layer order for each rank.
RANK_HASHES = (
    (  # rank 0
        "006a5ab857eefb464b02aee180698092214a396f36d2b0cb04b9dd6c5c75f338",
        "33c5d258e8b8dab808830d54d1ff31785265ae35740ee740f036036a0e05712e",
        "99176b3fca7c1d70f1b41a0ca25d6c513b90e2eca07ad834670dc159132c476b",
        "41fa51405d11cd3e069cf16bbaa8ba14be86a412d6caa93d7a383fe1a6c71251",
        "1dd02ae29cc5e4f5932c35246fca4ac1a6b8063da98c4de0cc6f7f2769e41da6",
        "a260c37cd6db0d20f21a5e9176d3cd061644cdf8dfe2e7b78e33da8cf62fb421",
        "2e16eadfc7e572bd761abd939cdcb7035cf7af81db0d7368eda55df5ab610615",
        "620ebb8d983f549d041f1394add59cf690eb43a5a5b6eeda0c10e40ec5d4753a",
        "03ca5950763561f1eddaf78601be2be97ed9dd3dbea8df0f6090081937916da0",
        "ef118453b00f02994bb73d582db44143952ec6ea2dad7adb27d469b5c543d6fa",
        "907d6f7b66aa7214455833e92bdc7f9263ecda73b0cd1908b58aee1dc343c1f5",
        "72d33a7fedab7556d330b67e260a247a4cee89ce4d93207b50b3e634cea79e58",
        "8d68b281a972aa6a3a2e673f1416ce2306d494a5b60ff70640c10d74c3d8852e",
        "2346a2b9caa28e0cec02f3425990c3e7b233c9a3fa14f245d2cbf9484fe98ef2",
        "1b201b4c2121916560ff9e913e16e04df312ffaca5b51bc3c50e2c6bac40c3a8",
        "fb654fb97fc251758d507d7dce3b09d0e4d3073103c7b6a74cadd4b174732e52",
        "49d5eea5af9763fb4970158fdb32762856d9a7e0285f0a5bff83115bdb4b9f69",
        "bf699e92647d1f1141313d4f489fc920b2a064c68267c598347c62f7679dc038",
        "0c4f56dd28842eec79b7b64e19ec1416c0cc35a268199df94517076a8410ebf5",
        "45a84df606ea01e506ebaa93ad39e8e16cfb51b6bae7bc996e350f4f4b3ab3f1",
        "3f66d03389daeeac1bc1c93df1a2294bf391badd25d5fc69dd580fe035448624",
        "26bdb3c63c0a1bfd22f3b68327922ea9153a1ebe4dd0e2acdd30c22051023c5e",
        "2de649147e3681e0859b1f8093390729467609ff393edcf360213fb842a64da3",
        "df21d6cb39880dc51b1b52eede51cc16b1956426dc6684d3d85ef5899798ed06",
        "221f979431d08c6152c7b021c573565a2e0972a2c9e9c21183c08c686f6fc8c0",
        "3c5effea3b2c008c7faa5c1bc2d1c468df6a56485edfaf247808b1bab938dc54",
        "20ca0172d94a9409e8036281d5267ca10d41b19f717d917fa98f27b93bc93e03",
        "14435935f8b866f60cbaeaacdaedcf9c92ba1ca46594e3a5f471cae104bee84a",
        "d1546b5a5ef9f830fcd01ab3a0005b79daef75287209168fa7571d15939bb71e",
        "eca7d45b46c46ab5508da7cc08dd5b608827107b779e5d21d24aa136ba5d6696",
        "738bb6290a6c93f4efa542fe7bd506edb88bbde722dc4404f66953f706f27987",
        "cefaf11571b589bc09689e2202486520fe2672c035b227f5bc153c34bb17df07",
        "64a484043310b812504f1b759484e7cf10e172fd769d3139c7526715a9c5322a",
        "232c73a66ce220a1a39fdea2a6654ecc5834a9aac08a50ce03a8e3d985d5b229",
        "0d5b361ac65a3e8fcda92c623a5e6d5cfd1c42a6545e16f246b2e0b3ddbb3b23",
        "f41f1b88fc9b91208d1e26b72c9deb91fb5ffcdb5137d0406b8bc1f1853ad8e9",
        "2c2bcb1f62bfe0dcb13c1a04ed6003e3f3e9c392f41c3657e4b1a796884b05ab",
        "c98265207f2cb676223d8e4151ec861b8063afc8e88b253d7bf108b29cee463d",
        "2b4f407aa66fb7049a3515af9d2b1c50b4ab57fb4e42cd3e4dad1ab4eb045751",
        "f20ae62172132900e51075a06f99d92da326d48c2a582d21257391cbd91b320d",
        "3d4c8e59087ffd7422d391568218dde85af13309befc0dfbd6dcd647c2d58ac9",
        "32d416698216ee8420a1885115cfe3be836da7b988a033a4747045ae6dabe3a3",
        "14a976f6d69b103f927504879a57497aa20896a967edd974482c842fec07522d",
        "062b323a7c179914318c88e185c531d5a699da9819984db20bb456b491fea628",
        "d7e0173db47f29c808ef2ded071d275bba89bedfb74df10f2b92e60ec488a045",
        "3744813a8504ec4e7fc4cc545ff030c2d5230131cb067b5b7f183f894737b185",
        "682b35b4e552103c3baa3c7d2d06ddbee9c6e1ec27a642ee19fd0efa18fe7276",
        "4de4c713fef0dd28352b5b68e04d1b9c84977a80d3576aa0f0b365eaf5ae1619",
    ),
    (  # rank 1
        "c7d2d36e28953e9f1415a71f5cb57086f835d33ae24ea437bf0201c6e28ee54e",
        "3ed8f34093b4f95c414e74369ece2b6fc312c9981b37b221ab40b7ed94922a75",
        "61dd7beca3619bc40acf6fba33796d62f013033662a0542989a1f4bd740268ed",
        "2cf594614e05693bcb517e95bdbc0cf7faf8921e0cc90d225d8fcf8e1fae0d1c",
        "e3c4deadc28f494d2376ab31a698c4c89ceedcd1d24fc9ef5171e6b0f9b6a4cf",
        "add9974c953cda948d1330375fccad27ace478eef9842bb80340e179c37a57a6",
        "52851c048aef8e0b5b699c86f3b066c553deeb78370bc283da37278458d585a6",
        "d4fcd6dfe410e650c0081188d77a43b1b62f40ddc8175304e3efc32aca33b942",
        "abaf2b50b0f0d4288cae93613662297738f6d1d076ceda5df425efa42cd99191",
        "ef5e06859acabacfe5ed9e46628c05b363165bbf706cf70dfd55e1d71d413f52",
        "9fb95a343f3ed3558a0653313beb226840969a2f90bc7040e8efdc5e6cf1669c",
        "cbe6ced1b35ad8807660010e6c2b2562f6b1805f89a107de675f0b7e8d5ae983",
        "6d1c782c0fab176613af57834a54f4e241124313c251f16150e3f699f0f9ca45",
        "1c0a4cbfe13104faf3bf09de5385608aefe93d8ccd169c7202d01d1afa8d889f",
        "fe5a1b72aab60ef1bd38523cca7a68e80d2dd5fd2b5ea69e8f1e6eb6f2cb1be7",
        "63f910d60f9e8bd6518f090f90537a506a78a603737ddf958659ee431739a2d7",
        "344e3027f0a548ace13dd886b35012d67604be2b990c983eed4735f46c880897",
        "b9eaed461ca800aa6e56c0963f3481a89b77acf64f1553342982bd6abfb0653f",
        "9a2d8318aa691c06168a9ad7edb558db64badb483a7905e3c0f9df55612d73be",
        "aa03517ef3cedfe38272ef37bb94415149efe5861516991b4dbaf22d3d899efd",
        "ab1e28591159ea2d47fe4442975453a8840af64098efe5ff87334cc4da02daa9",
        "6861ecdd104b1356c2a4cf74afe6e647af0507ba0effb617d980311144b94a4e",
        "21d50c5fb7ab7c48e4cf7d1567f7a066d990d7d4ac2c10214449a04d4bc4d482",
        "9dbe4dac91c2f049f374bcccb2da2f84a28fdeec79a7fc2e89a729fb799a8d57",
        "e5243e002772c4612f8007eac9c8600f682178771793ea662abb4f96c7946778",
        "900d80c00840d200e282a09fdb984791bb02e3a285f3060e2a284fe170e332f5",
        "c5df64fc0e9d0f4f7ffd3e7dbde91c318ac1127c15f0f8c312c63de200179fc1",
        "660a3c875ce17758a48258222e4bf87a6360afd92669e969de985441b1c898a4",
        "aae22799e910d286f84379035f1bf0cac89be189c699587f697410d6a384c774",
        "637190c44f28d9644b8b2450d0a7281a35f2a4b421c63be4fda62ea3d25a1b12",
        "f8859b575a7e6360c9ca3859ae9dbcd7985d7e63940fd3b88311b8e0db45c62c",
        "b24c3538cd02da262eed00e5ed8d86abcd9291e33677e4ac2b328871bf1fe73e",
        "8667017b275f006fb38c801dae1553f12844bc74bbfa0327c435f3e81b00f67f",
        "1b0acba634edd10f51873f3d4882a117083e902c314cbdee0dbe046ebbd4e852",
        "242d42d595066aa58bb3b1adfb9fa32a685dbda175dff18541a0db20b2fa7063",
        "ef488db259c15de2be0ff5bd32d1aeb02aefc50db73e16127979e08a52cb33fd",
        "404a6a4a40d420e2ce7d78ef35f52ee0351e99710e059389cbf41ab83424b24a",
        "9ebe1d9c2cf0de2ecd48ef222c10c167d48f6e3b085bf5b6966a3d68359db70c",
        "10d4d998679865fbf1691eaafb6dca221e6c08a05d6f808d67e740c5a9f7902d",
        "54ba8548bb360f74c680c6f6ab55df97ff0c9a5084d166db93632f6d258284be",
        "5bd294311c9ecb38b98d535243f4407e5f01a6ad821573f174325d8d73c8ba1e",
        "d0b620e405845547db19817bace18ade05ad8cb6fe2b365af069e32f98900d6e",
        "b545ac5a8eabcd899e72cacddef5d1a144734598ba22c8718671ad19c89e5e91",
        "822d427165af0ea40747957672f98d03eced2e8df3dc71e92dd2f7770d80111e",
        "58b4baa9cf87439e0fb395917650916a9252346d60513ad96f92c4093a34540a",
        "8e117d9ff22b16201638d8fbb56683a0590e8eab902593aeb2851484eb8e305c",
        "f844365d1f544e2c7a3b1ae93d59a5808d25211a0160c44d61b70ee73ff13d6b",
        "97245e5f4a519f310e8b0b4d3c34c57f123e2fdc7f7b14e3b722743ef0870c49",
    ),
    (  # rank 2
        "b6aa7781e628a657f56ddc5a2ed702d8175ddee9f423891aa819f9602e0addc3",
        "62b9faf92a9bf4571a6089abe30de3d0c69d029693957da6e2c90b80c297a76f",
        "148fcb5e6ca738df4de3c28e2a532cdd6fe3c8abeb9b1b92a5fdbdc3c92a4053",
        "bf4acc2588de1c8c9b69b8f0ff7b691109b9f8147ccb50eeea0f0b7d665f58b5",
        "2a8d857334324f02e389af6b94dfeb946419c3d72e13bcfc719f8b35cb63045c",
        "d57c15aacd96f690413e3c7895a3b30fcd5ea35b7f37eccd25aeb7ebe25ad795",
        "1d62a3683e8c591e22a43514b623589cda28db9f45f61e20221b4e4b22fe1fbd",
        "ca896d470dcc0178554b67b04deb2b35a521a6aeb478ce3191a8248010613dd5",
        "63406cc7919e85593f6effda5c62a5d6e7ff08ce6ee8635b66a6a43214bc81a6",
        "baec55afab6cfa1157ef67b9795810c3656006f1e4766fd7f4fd8e6337681ba1",
        "804e14f872816da4fc15c14908d4c468ac698f9733eb8001eda6278874438912",
        "f74856163f488661cf493f428b2609344a8e15323da7fc2b2913cdcb300599e8",
        "19b879e88393bc99cb804e989bae723b25c187ccbbb75664ef2e9250524a97b4",
        "3b8192832596f690c4239ea00a52b209f825043dff5a02566176a062b37e30e1",
        "ceb026db5f49f5e9df6574280916d63beb555836a80638fdb2aefb39862e97e7",
        "49bfbaa24275d88edfe79f7dfefd08501de81d50c956beb51aa85687c5d942bf",
        "34ab9ba701954d88271ffa2323a6a93d9e88e126a0e27995c553b002d0d05b1c",
        "1a6ce55473d22338e97eae6c523da8b169bf140de6034bbf086645dfb05212ac",
        "45f8ec71e15cbc01bca349758a12a579079097a25f8ca56e4aadaca0ae7ee07c",
        "e4ebafd9a56186c2c1503cc3e7a889c44c58ab118c7b38f82732f4a918e90958",
        "21794ef7956492dddab7ef328e5b7a5739e6c422299dcd8665c56d16807f872f",
        "3babb73272a45701e7be1001eba7fe0be2c4d2102c58d9ef00f55b1b9fc3260e",
        "86b433b7cd132eb48e60fa285bc7465bf5676c322b8c850bc4996f623ab90e92",
        "ab735ddc9c8c6cd371b7b012ec59bdf1ca04975216d41520a29af7f5ed9f49f4",
        "dd9fad1bf1388b840937821d4e43606a0f2231db006cbb9d28db26193834f74f",
        "a1b36dbdfd7bace804c70131f0a29f247c6fd21866b5a19e1e241db41c27659c",
        "f2b939c9434ed990de6fdcfb27f925f3d25532eaa933da7aa2ee2d878f366b49",
        "4182f2e01c677ab779939ce4d99daba07161c3dc08a4b699f3cbda9b5eedaa1e",
        "0fa42c08ca4906e5b9e97a3f865fc93a366b77775be3d10aa9e53c0f274c1094",
        "1309cd55df79b1d44d00d30b7182fa4990d27b2247b1ec843d17d326c27e9989",
        "4afb101b1a106d92f8d105ab28739287fd36ad121f7720e8fd3fbac88a549d75",
        "f25e7f0a83cc297817f2150535289d3509873a783f6725c2e3bd3b89913cdace",
        "06bd89a1a21c6de1687e499690cefd78d31a9f5b845d57dd95c332f4a1a2ca96",
        "e07520307cf864dfde009df754fb5e5f13e8cdd3b83facbf7c104ccae8519e3d",
        "6618cb61717e851679d85b3f9dc25f7c67bf2d10d48383b4e5f74eae09ad1d00",
        "f98ba4faddd9fd739908a8d3e9ddfe9fa6860c9e3d6de6794024b6b1bdfa7f57",
        "317a07d2c71fb9805b56cb287b566002fe8972f5060560d2a1fd368b982c0136",
        "645406dafb28f3bcca522c9bc5f6c161d01a64b6be0c8f486556f4e5b4c7466f",
        "ff9be137d865fdfa5992893331b8a4b3380acc18b1c2e4fb0ae62d4507901f81",
        "41c77aa758866801b63e3187277f8782241784fbf32ad9cdad4392dca8f42914",
        "1fc50238b15ce450f01483fbee1c28d53fce533684f0bddcf90449277ace370b",
        "8438b31c7c34a72b7869ec57be19c8d2db7840801c5710ca2e2c0c78e71c274b",
        "5d21e6696cf0cee460cc6884abb8f6004664de5231a612fb4d0687197017c6dc",
        "fc514ad86158b44681ed8c2c7f5ea766bbcbc06b26405cd994f3300f3ad0dcfe",
        "b69c5bc938665c30b8deedac4a9d5153768dcb3faa58104432500c47ccb964c8",
        "0fe06154cf5434940f473d7f8e90f21146cca428c4a9345d860b1f6d0ad880e7",
        "27590be27bcbcf94045c5e62f94963c4e9782e6736ee5baf26d156c5c44803bf",
        "89304619a79420ee700db6112c0e1f31728b236fcd908e88ab1e26e7f2c0c216",
    ),
    (  # rank 3
        "fb4b742dbd41a3b1e39d12d50c52d888d9a559df1eafacfb71b49e2ee3ea6149",
        "b870fb3eca2b262ba7aad82204eba06d9d96de209552ba7d49c097275dbb433c",
        "03b57ff010863ee614b2e1e0f9a9e78525140a15e4c1b349127f6b7841d856ea",
        "7e6e85d65a3e632e08a7bb46cf99b55aed5263626ca2bfd33da43fb8459e1c14",
        "9c2196cda5be2fa73bf1b9343c5ae5ff623b51479d17301b76289ba32373f610",
        "b1eaa25113518119b91c8dad8f2dd920a4faf6cf53b83b41d125309ec4d73130",
        "6e0aa42f4cbd3ef172c4790b184df7d0f9c9a5b4ae9c89b5941ca046d5b37d3f",
        "63950e22d8877dd98bb5b0314aa646384c7b14f771df028f1bd13ba4e4f57c3f",
        "0f46b11c095886752e7c5172c5e91a90b5ddd41f5fba050e5eb99a1df80173a0",
        "d439c8cae577947c7f323bfe8c9a2dd9b35ad5832a842c5ff76da0f511c0d29f",
        "87c2695b064b9d4e91c439135a7acb33b9950465577e9019bc66ac0bd1d5cdbf",
        "40dcf2c5ee91ba6a605550d0a7cbe6698cb3b9dc69823b7a3bf8c78918818644",
        "3317d5d2f95cd9300ad893c9b40f692c179bd611f4b7962586e44a5d8dac493b",
        "2c0369b4ae67c54bb9a263926d08d75c2f00bae914130726cade7a3ebc0bbffb",
        "a7cb21da77f9683bdb7061d896081b7d848ae9cc95270428b0c03bd425b4666b",
        "3e73c3aaf094342671efe5c6ad8fa89bf3cfc1d3908dacb36a74a78df517d9be",
        "d95a9e0b75592a15c5c238f7fb7d6953a7e7044ade9ff18aa5d815c09fdb9aaa",
        "981a697a9c48e506e617bf050294a2e655760516189051800a955373dcb37250",
        "7bb076513aa6de31dbb50689425078635cbf7dc26ad223f4250abf41f7be85e4",
        "917e66909087a38555640421bbe0142aaa1eda598be1e79e02090454ff782122",
        "7fb62e5316d1494d5139607c376192520686d06af26daa8f13eee53824ae09b4",
        "5ea923b80c8c248ca4445078608b18946bea84214c2099ae1fe9019feca0a680",
        "66012b82ed321f2ea9c34fa1712db3b701792b08841a68371c29705bc8f621cb",
        "25a574bd6b62dfedbc0b33802464030a45e6963031f69e488aa4068603833e70",
        "0599ddf23ec33a53b4f95393da7b7c25cb1d99ec7ebc80d49368b6e0295f75b0",
        "c5d0bab8b92c9d93411563675c9ebce02ba72be6a8d36c150fc95ae801a05d8c",
        "4285ea009d8c821c18eaaa8e848b369113745d411b2a094258d05a6b165433cb",
        "de72cb1b9ea44279679f678111c63455b7814a62b5f87d4e5b1bf73bca08ed66",
        "ebdcfcafa487f9cab9b65203439ef44296b060779cfcad9ff62390398d99fb50",
        "ae92cf5440bab1ea204d77f4109047c8358a0c84d7fb1570545a293819c32473",
        "fccd3880469cbd349fe5b2b709412c2ce66612962d5c242fdba13ba8d579b666",
        "13ba733599871863a42a969b9acdda5da15e5fc675561929cd4d750df56e9114",
        "e009b587b6478b682b5846884f0d434b166c1b7ebbe4e9aa0bb4844549fef112",
        "19aa3a4b61163306e92aeb56c8ef7bbe67d6a4c3b22c5c4c3ae36c136c2a9550",
        "74b915b603a20e8bf4c469dbf27602dd722f9730456196f01852c7fe5d1bc1b0",
        "2fc8b502de11fbd569b1b0d2c7e30c64d18d4181271bdef2a0b57833840443a9",
        "6452ddc575bc83da960ab7a15c1f427a3e9c9319a54dad6c02093a97e4a06689",
        "0d574a67d39bcf4c66c4a41440f23eebf91200dd872a5ab4a88da0551aff9465",
        "f8496ccf57b49c32d024a94e212d47aeef84a7b7247781895caf4e00aa0c4342",
        "82000f633dc3b380eafa4e81f38066c4748e3ac622c4ab840373b4f26750b645",
        "b490070496e7fa9958052ba1b6644a5cf07af8069258e521c758d502267f78eb",
        "becd83b0d9f9bbfbf7868ff19a7acd23c3a05e8a4ddeac8ad7697daf2bfa5867",
        "3f4aaae2d0be3b3e49382c913956027816ddca12294d7a7ea82fe327a18c038b",
        "e2d23256b936b78416fa142abecb9add9ba9f39544fb67e712b4b45f7ec34160",
        "503cdcd356b0d90f7a9d88cc0de5a8c12083d095f8625e319eae127215981d24",
        "b34bf0d1722060081d2c40a80983f62ff33ffa4d636a95a23adb52594f3dee17",
        "a5ca40db5b8f29e62a8d244b25daed6ecf9d86b4f1c34408711bbdd6967ecd37",
        "b97a0c4002c624f749dbd304f2e58fc959626894be9432a0f2faff96a466a872",
    ),
)
NORMAL_COMMON = COMMON


def dense_sha256(model):
    return {"normal": NORMAL_COMMON[DENSE_SHARD][1], "derisked": DERISKED_SHA}[model]


def select_model(model):
    global MODEL, COMMON
    MODEL = model
    COMMON = dict(NORMAL_COMMON)
    COMMON[DENSE_SHARD] = (NORMAL_COMMON[DENSE_SHARD][0], dense_sha256(model))


def is_derisked_shard(name):
    return MODEL == "derisked" and name == DENSE_SHARD


def model_view():
    return VIEW if MODEL == "normal" else VIEW.with_name("view-derisked")


def hub_cache():
    home = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    home = Path(os.getenv("HF_HOME", home)).expanduser()
    return Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub"))).expanduser().resolve()


def snapshot(repo=REPO, revision=REVISION):
    return hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def blob_directory(name):
    repo = DERISKED_REPO if is_derisked_shard(name) else REPO
    return hub_cache() / ("models--" + repo.replace("/", "--")) / "blobs"


def older_cache_object(roots, names, expected, state):
    # Other revisions and unreferenced blobs may use opaque Xet filenames.
    base = hub_cache()
    size, digest = expected

    def candidates():
        for root in roots:
            for sibling in sorted(root.parent.glob("*")):
                if sibling != root and re.fullmatch("[0-9a-f]{40}", sibling.name):
                    for name in names:
                        yield sibling / name
        for root in roots:
            for blob in (root.parent.parent / "blobs").glob("*"):
                if not blob.name.startswith(".") and not blob.name.endswith(".incomplete"):
                    yield blob

    seen = set()
    key = digest if is_derisked_shard(names[0]) else names[0]
    for candidate in candidates():
        path = candidate.resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Hub cache file resolves outside the cache: {path}")
        if path in seen or not path.is_file() or path.stat().st_size != size:
            continue
        seen.add(path)
        identity = tuple(stamp(path))
        if state is not None and state["cache"].get(key) == list(identity):
            return path
        if cached_digest(path, identity, len(digest)) == digest:
            if state is not None:
                state["cache"][key] = list(identity)
            return path
    return None


def cached_object(name, expected, state=None):
    base = hub_cache()
    size, digest = expected
    view_path = model_view() / name
    if view_path.is_symlink():
        current = view_path.resolve()
        if current.is_relative_to(base) and current.is_file() and current.stat().st_size == size:
            if current.name == digest:
                return current
            if state is not None:
                return verify_object(current, name, expected, state)
    derivatives = (snapshot(DERISKED_REPO, DERISKED_REVISION),
                   snapshot(PREVIOUS_DERISKED_REPO, PREVIOUS_DERISKED_REVISION))
    if name == DENSE_SHARD:
        roots = derivatives if is_derisked_shard(name) else (snapshot(),)
    else:
        roots = (snapshot(), *derivatives)
    # The shared files are byte-identical in both pinned releases. Prefer
    # the original filename, then try another name for the same Git object.
    aliases = [alias for alias, pin in COMMON.items() if alias != name and pin == expected]
    for candidate in [name, *aliases]:
        for root in roots:
            path = root / candidate
            if path.is_file():
                if not path.resolve().is_relative_to(base):
                    raise ValueError(f"Hub snapshot file resolves outside the cache: {path}")
                return path
    # The Hub stores identical blobs separately by repository. An already-cached
    # MTP or tokenizer can be read in place; no need to copy it into a second repo.
    for path in base.glob(f"models--*/blobs/{digest}"):
        if path.is_file() and path.stat().st_size == size:
            return path
    return older_cache_object(roots, [name, *aliases], expected, state)


def fetch_missing(files, offline, state):
    missing = [name for name, expected in files.items() if cached_object(name, expected, state) is None]
    if not missing:
        return
    if offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}:
        raise ValueError(f"{len(missing)} required objects absent from the pinned offline cache; first: {missing[0]}")
    repo, revision = (DERISKED_REPO, DERISKED_REVISION) if MODEL == "derisked" else (REPO, REVISION)
    download(repo, revision, missing)


def download(repo, revision, files):
    executable = shutil.which("hf")
    if not executable:
        # Noninteractive SSH commonly omits the official user's CLI installation from PATH.
        user_cli = Path.home() / ".local/bin/hf"
        if user_cli.is_file() and os.access(user_cli, os.X_OK):
            executable = str(user_cli)
    if executable:
        subprocess.run([executable, "download", repo, *files, "--revision", revision,
                        "--cache-dir", str(hub_cache())], check=True)
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ValueError("Install the Hugging Face hf CLI or huggingface_hub to download missing assets.") from None
        snapshot_download(repo, revision=revision, cache_dir=str(hub_cache()), allow_patterns=files)


def file_identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def stamp(path):
    return file_identity(path.stat())


def file_digest(path, digest):
    with path.open("rb") as fp:
        while block := fp.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def object_digest(size, digest_length):
    return hashlib.sha256() if digest_length == 64 else hashlib.sha1(f"blob {size}\0".encode())


@lru_cache(maxsize=512)
def cached_digest(path, identity, digest_length):
    # Same-size expert files can appear as anonymous blobs. Read each candidate
    # only once per process, even when checking all 48 layers.
    result = file_digest(path, object_digest(identity[2], digest_length))
    if tuple(stamp(path)) != identity:
        raise ValueError(f"Hub file changed during validation: {path}")
    return result


def verify_object(path, name, expected, state):
    if path is None or not path.resolve().is_relative_to(hub_cache()):
        raise ValueError(f"Missing or externally linked Hub object: {name}")
    size, digest = expected
    fingerprint = stamp(path)
    if fingerprint[2] != size:
        raise ValueError(f"Unexpected published file length: {path}")
    key = digest if is_derisked_shard(name) else name
    if state["cache"].get(key) != fingerprint:
        if size >= 1 << 30:
            print(f"Verifying published {name} ({size / 1e9:.2f} GB)", file=sys.stderr, flush=True)
        if cached_digest(path.resolve(), tuple(fingerprint), len(digest)) != digest or stamp(path) != fingerprint:
            raise ValueError(f"Published file checksum mismatch or file changed during validation: {path}")
        state["cache"][key] = fingerprint
    return path


def verify_cache(name, expected, state):
    return verify_object(cached_object(name, expected, state), name, expected, state)


def missing_common():
    # Transfer a shared content object once, even if the release names it twice.
    unique = {}
    for name, expected in COMMON.items():
        unique.setdefault(expected, name)
    missing = []
    for expected, name in unique.items():
        blobs = blob_directory(name)
        existing = cached_object(name, expected)
        slot = blobs / (".inkling-" + expected[1] + ".partial")
        if existing is not None and os.path.lexists(slot):
            # The previous writer may have died after publishing the hardlink.
            with locked_blobs(blobs):
                if os.path.lexists(slot):
                    verify_object(existing, name, expected, {"cache": {}})
                    blob = blobs / expected[1]
                    finish_common_links(name, existing, blob)
                    clear_partial(slot, blob)
        if existing is None:
            missing.append(name)
    return missing


def stream_common(name, output):
    expected = COMMON[name]
    src = cached_object(name, expected)
    if src is None or not src.resolve().is_relative_to(hub_cache()) or src.stat().st_size != expected[0]:
        raise ValueError(f"Missing published shared object: {name}")
    # The receiver verifies all bytes against the release pin before publishing.
    with src.open("rb") as fp:
        shutil.copyfileobj(fp, output, CHUNK)


@contextmanager
def locked_blobs(blobs):
    if not blobs.resolve().is_relative_to(hub_cache()):
        raise ValueError("Hub blob directory resolves outside the cache")
    blobs.mkdir(parents=True, exist_ok=True)
    directory = os.open(blobs, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield directory
    finally:
        os.close(directory)


def partial_payload(slot, blob):
    s = slot.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError(f"Foreign or unsafe shared-object staging directory: {slot}")
    items = list(slot.iterdir())
    if not items:
        return None
    if len(items) != 1:
        raise ValueError(f"Unexpected files in shared-object staging directory: {slot}")
    p = items[0]
    s = p.lstat()
    marker = f"payload-{s.st_ino:x}"
    blank = p.name == "new" and s.st_size == 0 and s.st_nlink == 1
    linked = s.st_nlink == 2 and blob.is_file() and p.samefile(blob)
    if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or
            not (blank or p.name == marker) or not (s.st_nlink == 1 or linked)):
        raise ValueError(f"Foreign or unsafe shared-object partial: {p}")
    return p


def clear_partial(slot, blob):
    payload = partial_payload(slot, blob)
    if payload is not None:
        payload.unlink()
    slot.rmdir()


def finish_common_links(name, existing, blob):
    if not blob.is_file():
        return  # cached in another repository
    expected = COMMON[name]
    if existing is not None and not existing.samefile(blob):
        verify_object(blob, name, expected, {"cache": {}})
    root = snapshot(DERISKED_REPO, DERISKED_REVISION) if is_derisked_shard(name) else snapshot()
    for alias, other in COMMON.items():
        if other != expected:
            continue
        target = root / alias
        if not target.parent.resolve().is_relative_to(hub_cache()):
            raise ValueError(f"Snapshot directory resolves outside the cache: {alias}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.symlink_to(os.path.relpath(blob, target.parent))
        except FileExistsError:
            if not target.is_file() or not target.samefile(blob):
                verify_object(target, alias, expected, {"cache": {}})


def receive_common(name, stream):
    size, digest = COMMON[name]
    blobs = blob_directory(name)
    blob = blobs / digest
    slot = blobs / (".inkling-" + digest + ".partial")
    with locked_blobs(blobs) as directory:
        existing = cached_object(name, COMMON[name])
        if existing is not None:
            verify_object(existing, name, COMMON[name], {"cache": {}})
        if os.path.lexists(slot):
            clear_partial(slot, blob)
        h = object_digest(size, len(digest))
        out = None
        temporary = None
        try:
            if existing is None:
                slot.mkdir(mode=0o700)
                path = slot / "new"
                out = path.open("xb")
                opened = os.fstat(out.fileno())
                temporary = slot / f"payload-{opened.st_ino:x}"
                path.rename(temporary)
                slotfd = os.open(slot, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(slotfd)  # persist the ownership marker before writing large payloads
                finally:
                    os.close(slotfd)
            remaining = size
            while remaining:
                data = stream.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError(f"Incomplete shared object: {name}")
                if out is not None:
                    out.write(data)
                h.update(data)
                remaining -= len(data)
            if stream.read(1) or h.hexdigest() != digest:
                raise ValueError(f"Shared object checksum or extent differs: {name}")
            if out is not None:
                out.flush()
                os.fsync(out.fileno())
            if temporary is not None:
                try:
                    os.link(temporary, blob)
                except FileExistsError:
                    verify_object(blob, name, COMMON[name], {"cache": {}})
                os.fsync(directory)
            finish_common_links(name, existing, blob)
        finally:
            if out is not None:
                out.close()
            if temporary is not None:
                clear_partial(slot, blob)


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def layout(count):
    scales = align(HEADER.size + count * META.size)
    words = align(scales + count * 3 * SCALES * 2)
    return scales, words, align(words + count * 3 * WORDS * 4)


@lru_cache(maxsize=1)
def xxh64():
    try:
        fn = ctypes.CDLL(ctypes.util.find_library("xxhash") or "libxxhash.so.0").XXH64
    except OSError as exc:
        raise ValueError("Rank slicing requires the system libxxhash library (Ubuntu: libxxhash0).") from exc
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong]
    fn.restype = ctypes.c_ulonglong
    return fn


def hash_section(data, start, length):
    # The pointer addresses a private map of a file opened read-only. XXH64 only reads it.
    pointer = ctypes.addressof(ctypes.c_char.from_buffer(data, start))
    return xxh64()(pointer, length, 0)


def header(data, layer, count, rank=None):
    scales, words, total = layout(count)
    if len(data) != total:
        raise ValueError(f"Wrong TFPW extent for layer {layer}: {len(data)}")
    h = list(HEADER.unpack_from(data))
    if (h[:8] != [0x57504654, 3, layer, count, count * 3, HIDDEN, INTER, 1] or
            h[9:14] != [count * 3 * WORDS, count * 3 * SCALES, HEADER.size, scales, words]):
        raise ValueError(f"Wrong TFPW geometry or sections for layer {layer}")
    if rank is not None and h[18].rstrip(b"\0") != f"tfq3-small-ep4-r{rank}".encode():
        raise ValueError(f"Wrong expert rank in layer {layer}")
    return h


def expert_meta(data, h, first, count):
    start = h[11] + first * META.size
    meta = bytearray(data[start:start + count * META.size])
    for i in range(count):
        original = 3 * (first + i)
        off = i * META.size
        m = META.unpack_from(meta, off)
        if (m[0] != 4 or m[2:5] != tuple((original + j) * WORDS for j in range(3)) or
                m[5:8] != tuple((original + j) * SCALES for j in range(3))):
            raise ValueError(f"Unexpected TFQ4 projection offsets at expert {first + i}")
        if first:
            struct.pack_into("<3Q3I", meta, off + 8, *[n - first * 3 * WORDS for n in m[2:5]],
                             *[n - first * 3 * SCALES for n in m[5:8]])
    return meta


def section_chunks(data, offset, size):
    for i in range(0, size, CHUNK):
        yield data[offset + i:offset + min(i + CHUNK, size)]


def slice_chunks(path, rank, layer, verified=None):
    with path.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        initial = file_identity(os.fstat(fp.fileno()))
        if verified is not None and initial != verified:
            raise ValueError(f"Published layer {layer} changed after validation")
        h = header(data, layer, EXPERTS)
        first = rank * COUNT
        meta = expert_meta(data, h, first, COUNT)
        so = h[12] + first * 3 * SCALES * 2
        wo = h[13] + first * 3 * WORDS * 4
        ns, nw = COUNT * 3 * SCALES, COUNT * 3 * WORDS
        out_scales, out_words, total = layout(COUNT)
        checks = (hash_section(meta, 0, len(meta)), hash_section(data, so, ns * 2), hash_section(data, wo, nw * 4))
        h[3:5] = [COUNT, COUNT * 3]
        h[8:] = [h[8] // WORLD, nw, ns, HEADER.size, out_scales, out_words, *checks, 0,
                 f"tfq3-small-ep4-r{rank}".encode()]
        yield HEADER.pack(*h)
        yield meta
        yield bytes(out_scales - HEADER.size - len(meta))
        yield from section_chunks(data, so, ns * 2)
        yield bytes(out_words - out_scales - ns * 2)
        # Keep at least one payload byte until we know the verified inode was stable
        # throughout the transfer. On a cache race the receiver sees a short stream.
        yield from section_chunks(data, wo, nw * 4 - 1)
        tail = data[wo + nw * 4 - 1:wo + nw * 4] + bytes(total - out_words - nw * 4)
        if file_identity(os.fstat(fp.fileno())) != initial:
            raise ValueError(f"Published layer {layer} changed while reading")
        yield tail


def slice_digest(path, rank, layer, verified=None):
    digest = hashlib.sha256()
    for block in slice_chunks(path, rank, layer, verified):
        digest.update(block)
    return digest.hexdigest()


def verify_slice(path, rank, layer):
    with path.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        h = header(data, layer, COUNT, rank)
        expert_meta(data, h, 0, COUNT)
        checks = [hash_section(data, h[11], COUNT * META.size),
                  hash_section(data, h[12], h[10] * 2), hash_section(data, h[13], h[9] * 4)]
        if checks != h[14:17]:
            raise ValueError(f"Corrupt expert section at rank {rank}, layer {layer}")


@contextmanager
def lock_view(create=False):
    if create:
        VIEW.mkdir(exist_ok=True)
    if VIEW.is_symlink() or not VIEW.is_dir():
        raise ValueError(f"Expected a rank-local view directory: {VIEW}")
    fd = os.open(VIEW, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.unlink(missing_ok=True)
    try:
        with tmp.open("x") as out:
            json.dump(value, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_state(rank, initialize=False):
    path = VIEW / ".prepare.json"
    if not path.is_file():
        # The first atomic marker write may have lost power before rename.
        if not initialize or set(VIEW.iterdir()) - {VIEW / ".prepare.json.tmp"}:
            raise ValueError(f"Run init in a fresh recipe view; cannot adopt an unregistered view at {VIEW}")
        state = {"repo": REPO, "revision": REVISION, "rank": rank, "cache": {}, "slices": {}}
        write_json(path, state)
        return state
    state = json.loads(path.read_text())
    if (state["repo"], state["revision"], state["rank"]) != (REPO, REVISION, rank):
        raise ValueError("Existing view belongs to a different revision or rank")
    return state


def replace_with_reference(path, src):
    tmp = path.with_name(path.name + ".link.tmp")
    tmp.unlink(missing_ok=True)
    try:
        tmp.symlink_to(src)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def reference(name, src, create, view=None):
    view = VIEW if view is None else view
    path = view / name
    if not path.parent.resolve().is_relative_to(view):
        raise ValueError(f"Rank view directory resolves elsewhere: {path.parent}")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(path):
            path.symlink_to(src)
        elif path.is_symlink() and not path.exists() and path.resolve().is_relative_to(hub_cache()):
            # Restore a formerly valid cache reference after the Hub snapshot was pruned.
            replace_with_reference(path, src)
    if not path.is_symlink() or path.resolve(strict=True) != src.resolve(strict=True):
        raise ValueError(f"Unexpected cache reference: {path}")


def common_files(state, create):
    view = model_view()
    if create:
        view.mkdir(exist_ok=True)
    if view.is_symlink() or not view.is_dir():
        raise ValueError(f"Expected a rank-local model directory: {view}")
    for name, expected in COMMON.items():
        reference(name, verify_cache(name, expected, state), create, view)
    index = json.loads((view / "dense-source/model.safetensors.index.json").read_text())["weight_map"]
    if set(index.values()) != {Path(n).name for n in COMMON if n.startswith("dense-source/") and n.endswith(".safetensors")}:
        raise ValueError("Dense index points outside the four published weight shards")
    if view != VIEW:
        # Experts and the rank descriptor live in exactly one place. A fresh
        # worker receives its slices after init, so links may initially dangle.
        for name in (*LAYERS, "rank.json"):
            path = view / name
            target = VIEW / name
            if create and not os.path.lexists(path):
                path.symlink_to(target)
            if not path.is_symlink() or path.readlink() != target:
                raise ValueError(f"Unexpected shared rank reference: {path}")


def rank_snapshot(rank):
    if rank not in range(WORLD):
        raise ValueError(f"Invalid expert rank: {rank}")
    return snapshot(RANK_REPO, RANK_REVISION) / f"rank-{rank}"


def rank_blob(rank, layer):
    if layer not in range(len(LAYERS)):
        raise ValueError(f"Invalid expert layer: {layer}")
    root = rank_snapshot(rank).parents[2]
    blobs = root / "blobs"
    if blobs.resolve() != blobs:
        raise ValueError(f"Unexpected local rank-cache directory: {blobs}")
    return blobs / RANK_HASHES[rank][layer]


def valid_rank_bytes(path, expected, receipt):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != layout(COUNT)[2]:
        return False
    current = stamp(path)
    if receipt and receipt.get("sha256") == expected and receipt.get("stat") == current:
        return True
    return cached_digest(path.resolve(), tuple(current), 64) == expected and stamp(path) == current


def link_rank_snapshot(rank, layer, blob):
    link = rank_snapshot(rank) / f"layer_{layer:02d}.tffpw"
    if link.parent.resolve() != link.parent:
        raise ValueError(f"Unexpected local rank snapshot directory: {link.parent}")
    link.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(link):
        link.symlink_to(os.path.relpath(blob, link.parent))
        # The bytes and their cache reference must be durable before dropping
        # an older recipe directory's last hardlink to a migrated slice.
        for folder in (blob.parent, *link.parents):
            fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            if folder == hub_cache():
                break
    if not link.is_symlink() or link.resolve(strict=True) != blob:
        raise ValueError(f"Unexpected rank cache reference: {link}")
    return link


def clear_rank_partial(path):
    if os.path.lexists(path):
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Unexpected partial rank slice: {path}")
        path.unlink()


def link_rank_bytes(src, blob):
    # Same-volume migrations preserve the original inode. On separate volumes the
    # cache needs an actual transfer. Verify before replacing the recipe's old path.
    try:
        os.link(src, blob)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        partial = blob.with_name(blob.name + ".incomplete")
        clear_rank_partial(partial)
        try:
            with src.open("rb") as source, partial.open("xb") as dest:
                shutil.copyfileobj(source, dest, CHUNK)
                dest.flush()
                os.fsync(dest.fileno())
            if not valid_rank_bytes(partial, blob.name, None):
                raise ValueError(f"Rank slice changed during transfer: {src}")
            os.replace(partial, blob)
        finally:
            partial.unlink(missing_ok=True)


def bind_rank_slice(rank, layer, state, src=None):
    """Bind a verified local slice to the Hub snapshot and recipe view. Caller holds the view lock."""
    name = f"layer_{layer:02d}.tffpw"
    dest = VIEW / name
    blob = rank_blob(rank, layer)
    digest = blob.name
    receipt = state["slices"].get(name)
    # A foreign checkout can use this same Hub cache, so serialize blob publication.
    if src is None and not blob.exists():
        return False
    with locked_blobs(blob.parent):
        if os.path.lexists(blob):
            if not valid_rank_bytes(blob, digest, receipt):
                if blob.is_symlink() or not blob.is_file():
                    raise ValueError(f"Unexpected rank cache object: {blob}")
                return False  # receive repairs it from the pinned source stream
        elif src is None or not valid_rank_bytes(src, digest, receipt):
            return False
        else:
            link_rank_bytes(src, blob)
        snapshot_file = link_rank_snapshot(rank, layer, blob)
        if not dest.is_symlink() or dest.readlink() != snapshot_file:
            if dest.is_symlink() and (not dest.resolve().is_relative_to(hub_cache()) or
                                      (dest.exists() and not dest.samefile(blob))):
                raise ValueError(f"Unexpected cache reference in rank view: {dest}")
            if os.path.lexists(dest) and not (dest.is_symlink() or dest.is_file()):
                raise ValueError(f"Unexpected rank file type: {dest}")
            if dest.is_file() and not dest.samefile(blob) and not valid_rank_bytes(dest, digest, receipt):
                raise ValueError(f"Existing view file differs from the pinned rank slice: {dest}")
            replace_with_reference(dest, snapshot_file)
        state["slices"][name] = {"stat":stamp(blob), "sha256":digest}
    return True


def missing_layers(rank, state):
    missing = []
    for layer, (name, expected) in enumerate(LAYERS.items()):
        dest = VIEW / name
        blob = rank_blob(rank, layer)
        if dest.is_symlink() and dest.readlink() == rank_snapshot(rank) / name:
            if dest.resolve() == blob and valid_rank_bytes(blob, blob.name, state["slices"].get(name)):
                state["slices"][name] = {"stat":stamp(blob), "sha256":blob.name}
            else:
                missing.append(layer)
        elif dest.is_symlink() and dest.is_file() and dest.stat().st_size == expected[0]:
            reference(name, verify_cache(name, expected, state), False)
        elif dest.is_file() or dest.is_symlink() or not os.path.lexists(dest):
            # init migrates old regular slices into the shared cache before the next start.
            missing.append(layer)
        else:
            raise ValueError(f"Unexpected rank file type: {dest}")
    return missing


def cache_rank_stream(rank, layer, stream, state=None):
    """Verify and install one source-derived rank slice without changing a recipe view."""
    name = f"layer_{layer:02d}.tffpw"
    blob = rank_blob(rank, layer)
    receipt = state["slices"].get(name) if state is not None else None
    with locked_blobs(blob.parent):
        existing = valid_rank_bytes(blob, blob.name, receipt)
        if os.path.lexists(blob) and (blob.is_symlink() or not blob.is_file()):
            raise ValueError(f"Unexpected rank cache object: {blob}")
        partial = blob.with_name(blob.name + ".incomplete")
        clear_rank_partial(partial)
        out = None
        try:
            if not existing:
                out = partial.open("xb")
            remaining = layout(COUNT)[2]
            h = hashlib.sha256()
            while remaining:
                data = stream.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError(f"Incomplete stream for layer {layer}")
                h.update(data)
                if out is not None:
                    out.write(data)
                remaining -= len(data)
            if stream.read(1) or h.hexdigest() != blob.name:
                raise ValueError(f"Rank {rank} layer {layer} stream differs from the pinned slice")
            if out is not None:
                out.flush()
                os.fsync(out.fileno())
                out.close()
                os.replace(partial, blob)
            link = link_rank_snapshot(rank, layer, blob)
            if state is not None:
                state["slices"][name] = {"stat":stamp(blob), "sha256":blob.name}
            return link
        finally:
            if out is not None:
                out.close()
            partial.unlink(missing_ok=True)


def receive(rank, layer, stream, state):
    cache_rank_stream(rank, layer, stream, state)
    if not bind_rank_slice(rank, layer, state):
        raise ValueError(f"Rank slice changed after caching: {layer}")


def adopt(rank, layer, src, expected, state):
    if expected != RANK_HASHES[rank][layer]:
        raise ValueError("Source slice-id differs from the pinned rank-slice SHA-256")
    if not valid_rank_bytes(src, expected, None):
        raise ValueError(f"Existing slice differs from the published source derivative: {src}")
    if not bind_rank_slice(rank, layer, state, src):
        raise ValueError(f"Cannot adopt a damaged rank cache object: {src}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("normal", "derisked"), default="normal")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("cache-path", help="print the absolute Hub directory to mount inside Docker")
    sub.add_parser("cached-layers", help="count full published layers available locally by file size")
    sub.add_parser("missing-common", help="list uncached shared objects for wired staging")
    for cmd in ("stream-common", "receive-common"):
        sub.add_parser(cmd).add_argument("name", choices=COMMON)
    for cmd in ("init", "missing", "stream", "receive", "check", "slice-id", "adopt"):
        p = sub.add_parser(cmd)
        p.add_argument("rank", type=int, choices=range(WORLD))
        if cmd == "init":
            p.add_argument("--source", action="store_true", help="fetch all full layers into this node's Hub cache")
            p.add_argument("--offline", action="store_true")
        if cmd in {"stream", "receive", "slice-id", "adopt"}:
            p.add_argument("layer", type=int, choices=range(len(LAYERS)))
        if cmd == "adopt":
            p.add_argument("file", type=Path)
            p.add_argument("sha256", help="expected slice-id computed on the verified source")
    args = parser.parse_args()
    select_model(args.model)
    if args.action == "cache-path":
        print(hub_cache())
        return
    if args.action == "missing-common":
        print(json.dumps(missing_common()))
        return
    if args.action == "stream-common":
        stream_common(args.name, sys.stdout.buffer)
        return
    if args.action == "receive-common":
        receive_common(args.name, sys.stdin.buffer)
        return
    if args.action == "cached-layers":
        count = 0
        for name, expected in LAYERS.items():
            cached = cached_object(name, expected)
            if cached is not None and cached.stat().st_size == expected[0]:
                count += 1
        print(count)
        return
    if args.action in {"stream", "slice-id"}:
        # rank here is the *destination*. Multiple destinations may stream from the same source.
        name = f"layer_{args.layer:02d}.tffpw"
        state = json.loads((VIEW / ".prepare.json").read_text())
        state = read_state(state["rank"])
        src = verify_cache(name, LAYERS[name], state)
        if args.action == "slice-id":
            print(slice_digest(src, args.rank, args.layer, state["cache"][name]))
        else:
            for block in slice_chunks(src, args.rank, args.layer, state["cache"][name]):
                sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
        return
    with lock_view(create=args.action == "init"):
        state = read_state(args.rank, initialize=args.action == "init")
        before = json.dumps(state, sort_keys=True)
        rank_path = VIEW / "rank.json"
        rank_info = {"rank": args.rank, "world": WORLD}
        if args.action == "init":
            xxh64()
            fetch_missing({**COMMON, **LAYERS} if args.source else COMMON, args.offline, state)
            common_files(state, True)
            if not rank_path.exists():
                write_json(rank_path, rank_info)
            for layer, (name, expected) in enumerate(LAYERS.items()):
                if cached_object(name, expected) is not None:
                    src = verify_cache(name, expected, state)
                    dest = VIEW / name
                    if dest.is_symlink() and dest.readlink() == rank_snapshot(args.rank) / name:
                        replace_with_reference(dest, src)
                        state["slices"].pop(name, None)
                    elif dest.is_file() and not dest.is_symlink():
                        if not valid_rank_bytes(dest, RANK_HASHES[args.rank][layer], state["slices"].get(name)):
                            raise ValueError(f"Existing view file differs from the pinned rank slice: {dest}")
                        replace_with_reference(dest, src)
                        state["slices"].pop(name, None)
                    reference(name, src, True)
                elif args.source:
                    raise ValueError(f"Source needs the verified full published layer at {snapshot() / name}")
                else:
                    dest = VIEW / name
                    src = dest if dest.is_file() and not dest.is_symlink() else None
                    bind_rank_slice(args.rank, layer, state, src)
        if rank_path.is_symlink() or json.loads(rank_path.read_text()) != rank_info:
            raise ValueError(f"Unexpected rank descriptor: {rank_path}")
        if args.action == "receive":
            receive(args.rank, args.layer, sys.stdin.buffer, state)
        elif args.action == "adopt":
            adopt(args.rank, args.layer, args.file, args.sha256, state)
        elif args.action in {"missing", "check"}:
            common_files(state, False)
            missing = missing_layers(args.rank, state)
            if args.action == "missing":
                print(*missing)
            elif missing:
                raise ValueError(f"Rank {args.rank} has missing or damaged layers: {missing}")
        if json.dumps(state, sort_keys=True) != before:
            write_json(VIEW / ".prepare.json", state)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"prepare: {error}")

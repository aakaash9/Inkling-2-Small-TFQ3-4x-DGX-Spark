#!/usr/bin/env python3
"""Serve an Inkling quant on an existing four-Spark official ring."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path
from prepare import DERISKED_REPO, PREVIOUS_DERISKED_REPO, REPO, dense_sha256

ROOT = Path(__file__).resolve().parent
MODELS = {"normal": REPO.split("/")[1], "derisked": DERISKED_REPO.split("/")[1]}
PREVIOUS_DERISKED_ID = PREVIOUS_DERISKED_REPO.split("/")[1]
IMAGE = "inkling-small-tfq3:1.3.8-stock-ring"
BASE_REV = "fb00ac31e4823c7370006a51f60b2727c997a205"
PATCH_SHA = "79a295db21e43c01727c35d0f2a52812778a6a8482c9cc5246d19dddf0958b59"
NCCL_LIB = "/usr/lib/aarch64-linux-gnu/libnccl.so.2"
NCCL_SHA = "fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0"
SECRET_MOUNT = "/run/inkling/rank-secret"
RECIPE = "inkling2-small-tfq3-4x-dgx-spark"
OWNER = "io.tensorfold.recipe"
PORT, MASTER, CONTEXT = 8888, 29551, 1048576
RANKS = range(4)
REQUIRED = {"NCCL_NET_PLUGIN":"none", "NCCL_IB_SUBNET_AWARE_ROUTING":"1",
            "NCCL_IB_MERGE_NICS":"0", "NCCL_ALGO":"Ring"}


def require(valid, message):
    if not valid:
        raise RuntimeError(message)


def parallel(fn):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fn, RANKS))


def ring_file(path):
    keys = {"CLUSTER_NODES","LOCAL_IP","IB_IF","ETH_IF","CLUSTER_LINKS"} | {"CONTAINER_"+k for k in REQUIRED}
    values = {}
    for line in path.read_text().splitlines():
        key, sep, raw = line.removeprefix("export ").partition("=")
        key = key.strip()
        if sep and key in keys:
            words = shlex.split(raw, comments=True)
            require(len(words)==1, f"Invalid {key} in {path}")
            values[key] = words[0]
    for k in keys:
        require(k in values, f"Missing {k} in {path}; use the official ring helper")
    for k, v in REQUIRED.items():
        require(values["CONTAINER_"+k]==v, f"Official ring requires {k}={v}")
    return values


class Ring:
    def __init__(self, values):
        self.nodes = values["CLUSTER_NODES"].split(",")
        require(len(self.nodes)==len(set(self.nodes))==4, "Expected four unique management addresses")
        for addr in self.nodes:
            ipaddress.IPv4Address(addr)
        require(values["LOCAL_IP"]==self.nodes[0], "Run on the head listed first in the official ring")
        self.nic, self.hcas = values["ETH_IF"], values["IB_IF"].split(",")
        require(len(self.hcas)==len(set(self.hcas))==4 and
                all(re.fullmatch(r"[\w.-]+", n) for n in [self.nic,*self.hcas]), "Invalid official NIC/HCA list")
        self.edges = {frozenset((r,(r+1)%4)):[] for r in RANKS}
        subnets = set()
        for link in json.loads(values["CLUSTER_LINKS"]):
            require(isinstance(link,dict) and len(link)==2 and all(n in self.nodes for n in link),
                    "Invalid ring link")
            edge = frozenset(self.nodes.index(n) for n in link)
            require(edge in self.edges and len(self.edges[edge])<2, "Expected two rails per neighboring pair")
            addresses = {self.nodes.index(n):str(ipaddress.IPv4Address(ip)) for n,ip in link.items()}
            lans = {ipaddress.IPv4Network(ip+"/24",strict=False) for ip in addresses.values()}
            require(len(lans)==1 and not lans.intersection(subnets) and len(set(addresses.values()))==2,
                    "Ring endpoints need distinct addresses on a dedicated /24 for each rail")
            subnets.update(lans)
            self.edges[edge].append(addresses)
        require(all(len(v)==2 for v in self.edges.values()), "Incomplete official four-node ring")

    def endpoint(self, rank, neighbor):
        return self.edges[frozenset((rank,neighbor))][0][rank]

    def addresses(self, rank):
        return sorted(rail[rank] for pair in self.edges.values() for rail in pair if rank in rail)


def environment(ring):
    return {
        **REQUIRED, "NCCL_RUNTIME_CONNECT":"1",
        "NCCL_NET":"IB", "NCCL_IB_DISABLE":"0", "NCCL_IB_ADDR_FAMILY":"AF_INET",
        "NCCL_IB_ROCE_VERSION_NUM":"2",
        "NCCL_IB_SUBNET_PREFIX_LEN":"24", "NCCL_PROTO":"LL,LL128,Simple",
        "NCCL_P2P_LEVEL":"SYS", "NCCL_MIN_NCHANNELS":"4", "NCCL_MAX_NCHANNELS":"4",
        "NCCL_CROSS_NIC":"1", "NCCL_IGNORE_CPU_AFFINITY":"1",
        "NCCL_DEBUG":"INFO", "NCCL_IB_HCA":",".join(ring.hcas), "NCCL_SOCKET_IFNAME":ring.nic,
        "GLOO_SOCKET_IFNAME":ring.nic, "NCCL_COMM_ID":f"{ring.nodes[0]}:{MASTER}",
        "TF_NCCL_LIB":NCCL_LIB, "LD_PRELOAD":NCCL_LIB,
        "TF_RANK_SECRET_FILE":SECRET_MOUNT,
        "TF_ROCE":"0", "TENSORFOLD_CUDA_KERNELS":"native", "CUDA_CACHE_PATH":"/root/.cache/cuda",
        "TF_INKLING_VERIFY_CHECK":"0", "TF_GRAPH_CACHE":"0", "TF_INKLING_PREFILL_AUDIT":"0",
        "TF_INKLING_PREFILL_ROWS":"4096", "TF_INKLING_ATTENTION_REUSE":"1", "TF_INKLING_CACHE_TAIL":"1",
        "TENSORFOLD_CUDA_MEMORY_LIMIT_GB":"112", "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
    }


def name(rank):
    return f"{RECIPE}-r{rank}"


def image_labels_match(labels):
    expected={"org.opencontainers.image.revision":BASE_REV,
              "io.tensorfold.inkling.patch":PATCH_SHA,
              "io.tensorfold.inkling.nccl-sha256":NCCL_SHA}
    return all((labels or {}).get(k)==v for k,v in expected.items())


def docker_args(rank, ring, root, hub, image, secret, model):
    base_view = str(Path(root)/"view")
    view = base_view if model == "normal" else str(Path(root)/"view-derisked")
    args = ["docker","create","--name",name(rank),"--label",f"{OWNER}={RECIPE}",
            "--label",f"{OWNER}.root={root}","--label",f"{OWNER}.rank={rank}",
            "--label",f"{OWNER}.model={MODELS[model]}","--label",f"{OWNER}.dense-sha256={dense_sha256(model)}",
            "--gpus","all","--network","host","--workdir",root,"--shm-size","32g",
            "--memory","112g","--memory-swap","112g","--ulimit","memlock=-1",
            "--ulimit","stack=67108864","--device","/dev/infiniband","--cap-add","IPC_LOCK",
            "--mount",f"type=bind,src={view},dst={view},readonly",
            "--mount",f"type=bind,src={hub},dst={hub},readonly",
            "--mount",f"type=bind,src={secret},dst={SECRET_MOUNT},readonly",
            "--mount",f"type=bind,src={root}/runtime-cache,dst=/root/.cache",
            "--entrypoint","/opt/inkling/tensorfold"]
    if model == "derisked":
        args.extend(["--mount",f"type=bind,src={base_view},dst={base_view},readonly"])
    for key,value in environment(ring).items():
        args.extend(["-e",f"{key}={value}"])
    return args+[image,"serve",view,"--backend","cuda","--device","0","--host","0.0.0.0",
                 "--port",str(PORT),"--name",MODELS[model],"--context",str(CONTEXT),"--parallel","1",
                 "--tp","4","--rank",str(rank),"--master",ring.nodes[0],"--master-port",str(MASTER),
                 "--temperature","0","--thinking"]


# Each official rail must have an active IPv4 RoCEv2 GID. Its index may differ across interfaces.
FABRIC = """import errno,ipaddress,json,sys,subprocess
from pathlib import Path
nic,hcas,expected=sys.argv[1],json.loads(sys.argv[2]),set(json.loads(sys.argv[3]))
if not (Path('/sys/class/net')/nic).exists(): raise SystemExit('Bootstrap NIC absent: '+nic)
seen=set();mtus=set()
for h in hcas:
 p=Path('/sys/class/infiniband')/h/'ports/1'
 if (p/'state').read_text().split(':')[-1].strip()!='ACTIVE': raise SystemExit('Inactive HCA: '+h)
 for entry in sorted((p/'gids').iterdir(),key=lambda f:int(f.name)):
  try:
   ip=str(ipaddress.IPv6Address(entry.read_text().strip()).ipv4_mapped)
   if ip not in expected or (p/'gid_attrs/types'/entry.name).read_text().strip()!='RoCE v2': continue
   iface=(p/'gid_attrs/ndevs'/entry.name).read_text().strip()
   break
  except OSError as e:
   if e.errno not in (errno.ENOENT,errno.EINVAL,errno.ENODATA): raise
 else: raise SystemExit('Missing official IPv4 RoCEv2 GID: '+h)
 state=json.loads(subprocess.check_output(['ip','-j','-4','addr','show','dev',iface]))[0]
 if 'LOWER_UP' not in state['flags'] or not any(a['local']==ip and a['prefixlen']==24 for a in state['addr_info']): raise SystemExit('Ring address/carrier differs: '+iface)
 seen.add(ip);mtus.add(state['mtu'])
if seen!=expected or len(mtus)!=1:raise SystemExit('Inconsistent GID addresses or MTUs')
print(mtus.pop())
"""
PREFLIGHT = """import socket,subprocess,sys
from pathlib import Path
rank=int(sys.argv[1])
p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
busy=[line for line in p.splitlines() if line.strip() and line.split(',',1)[-1].strip()!='/usr/libexec/gnome-remote-desktop-daemon']
if busy: raise SystemExit('GPU is busy: '+str(busy))
mem=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
if mem<100*2**30: raise SystemExit('100 GiB available RAM required before startup')
for port in ([8888,29551,29552] if rank==0 else [8888]):
 with socket.socket() as s:
  s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
  try:s.bind(('',port))
  except OSError as e:raise SystemExit(f'Port {port} unavailable: {e}')
"""
# Never overwrite a user's checkout. Once bootstrapped, updates are conditional on the old helper digest.
INSTALL_HELPER = """import fcntl,hashlib,os,sys,tempfile
from pathlib import Path
root=Path(sys.argv[1]);want=sys.argv[2];root.mkdir(parents=True,exist_ok=True)
dest=root/'prepare.py';receipt=root/'.inkling-prepare.sha256'
def digest(b):return hashlib.sha256(b).hexdigest()
def put(path,b):
 with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:tmp=Path(f.name);f.write(b)
 try:os.replace(tmp,path)
 finally:tmp.unlink(missing_ok=True)
lock=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
try:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if dest.is_symlink() or receipt.is_symlink():raise SystemExit('Refusing helper symlink')
 old=digest(dest.read_bytes()) if dest.exists() else None
 if old==want:sys.exit(0)
 if old and (not receipt.is_file() or receipt.read_text().strip()!=old):raise SystemExit('Different prepare.py in existing checkout; update that checkout first')
 data=sys.stdin.buffer.read()
 if digest(data)!=want:raise SystemExit('Incomplete prepare.py transfer')
 put(dest,data);put(receipt,(want+'\\n').encode())
finally:os.close(lock)
"""

# The key is transported exclusively through stdin/stdout. Probes return only the private path and digest.
SECRET_IO = """import fcntl,hashlib,json,os,re,stat,sys,tempfile
from pathlib import Path
mode,root=sys.argv[1:]
base=Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state')
if not base.is_absolute():raise SystemExit('XDG_STATE_HOME must be absolute')
family=base/'inkling2-small-tfq3-4x-dgx-spark'
folder=family/hashlib.sha256(os.fsencode(root)).hexdigest()[:32]
dest=folder/'rank-secret'
for part in (family,folder):
 if mode=='put':
  if part==family:base.mkdir(parents=True,exist_ok=True)
  part.mkdir(mode=0o700,exist_ok=True)
 try:s=part.lstat()
 except FileNotFoundError:
  if mode=='probe':print(json.dumps([str(dest),None]));sys.exit(0)
  raise
 if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:raise SystemExit('Unsafe private rank-secret directory')
fd=os.open(folder,os.O_DIRECTORY|os.O_NOFOLLOW)
try:
 fcntl.flock(fd,fcntl.LOCK_EX)
 try:r=os.open('rank-secret',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
 except FileNotFoundError:old=None
 else:
  with os.fdopen(r,'rb') as stream:
   s=os.fstat(r)
   if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=os.getuid() or stat.S_IMODE(s.st_mode) not in (0o400,0o600):raise SystemExit('Unsafe existing rank-secret permissions or ownership')
   old=stream.read(128)
   if not re.fullmatch(rb'[0-9a-f]{64}\\n?',old):raise SystemExit('Invalid existing rank-secret format')
 if mode=='probe':print(json.dumps([str(dest),hashlib.sha256(old).hexdigest() if old else None]))
 elif mode=='get':
  if old is None:raise SystemExit('Missing existing rank secret')
  sys.stdout.buffer.write(old)
 elif mode=='put':
  data=sys.stdin.buffer.read(128)
  if not re.fullmatch(rb'[0-9a-f]{64}\\n?',data):raise SystemExit('Invalid incoming rank-secret format')
  if old is not None:
   if old!=data:raise SystemExit('Existing rank secret differs; refusing to replace it')
  else:
   t,path=tempfile.mkstemp(dir=folder,prefix='.rank-secret-');tmp=Path(path)
   try:
    with os.fdopen(t,'wb') as stream:
     os.fchmod(stream.fileno(),0o600);stream.write(data);stream.flush();os.fsync(stream.fileno())
    os.link(tmp,dest,follow_symlinks=False)
   finally:tmp.unlink(missing_ok=True)
   os.fsync(fd)
 else:raise SystemExit('Unknown rank-secret action')
finally:os.close(fd)
"""


class Cluster:
    def __init__(self, ring, source, offline, model="normal"):
        self.ring,self.source,self.offline=ring,source,offline
        self.model=model
        require(source is None or source in RANKS, "Source rank must be between 0 and 3")
        default = "~/" + str(ROOT.relative_to(Path.home())) if ROOT.is_relative_to(Path.home()) else str(ROOT)
        self.remote_dir=os.environ.get("INKLING_REMOTE_DIR",default)
        require(self.remote_dir.startswith(("/","~/")) and self.remote_dir not in ("/","~/"),
                "INKLING_REMOTE_DIR must be an absolute path or a path beneath ~/")
        self.ssh_opts=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=10",
                       "-o","ServerAliveInterval=20"]
        if os.environ.get("INKLING_SSH_KEY"):
            self.ssh_opts+=["-i",str(Path(os.environ["INKLING_SSH_KEY"]).expanduser())]
        if os.environ.get("INKLING_SSH_USER"):
            self.ssh_opts+=["-l",os.environ["INKLING_SSH_USER"]]

    def command(self, rank, args, wired=False):
        args=list(map(str,args))
        if rank==0:return args
        opts=list(self.ssh_opts);target=self.ring.nodes[rank]
        if wired:
            opts+=["-o","Compression=no","-o","HostKeyAlias="+target]
            if rank==2:
                jump=self.ssh_opts+["-o","HostKeyAlias="+self.ring.nodes[1],"-W","%h:%p",self.ring.endpoint(1,0)]
                opts+=["-o","ProxyCommand="+shlex.join(jump)]
            target=self.ring.endpoint(rank,1 if rank==2 else 0)
        return opts+[target,shlex.join(args)]

    def run(self, rank, args, **kw):
        return subprocess.run(self.command(rank,args),check=True,**kw)

    def output(self, rank, args):
        return self.run(rank,args,stdout=subprocess.PIPE,text=True).stdout.strip()

    @lru_cache(maxsize=None)
    def root(self, rank):
        if rank==0: return str(ROOT)
        raw=self.output(rank,["python3","-B","-c","from pathlib import Path;import sys; print(Path(sys.argv[1]).expanduser().resolve())",self.remote_dir])
        require(raw.startswith("/") and raw!="/" and "," not in raw and "\n" not in raw,"Invalid remote recipe path")
        return raw

    def helper(self,rank,*args):
        return ["python3","-B",self.root(rank)+"/prepare.py","--model",self.model,*map(str,args)]

    def sync_helpers(self):
        helper=(ROOT/"prepare.py").read_bytes()
        pin=hashlib.sha256(helper).hexdigest()
        def install(rank):
            if rank:self.run(rank,["python3","-B","-c",INSTALL_HELPER,self.root(rank),pin],input=helper)
        parallel(install)

    def fabric(self):
        def check(rank):
            return int(self.output(rank,["python3","-B","-c",FABRIC,self.ring.nic,
                                         json.dumps(self.ring.hcas),json.dumps(self.ring.addresses(rank))]))
        mtus=parallel(check)
        require(len(set(mtus))==1 and mtus[0] in (1500,9000),"All four ranks must have the same configured MTU (1500 or 9000)")
        print(f"Four ring links verified on both rails, MTU {mtus[0]}",flush=True)

    def transfer(self,src,send,dst,receive):
        with subprocess.Popen(self.command(src,send,wired=True),stdout=subprocess.PIPE) as producer:
            try:
                result=subprocess.run(self.command(dst,receive,wired=True),stdin=producer.stdout)
            finally:
                producer.stdout.close()
            require(producer.wait()==0 and result.returncode==0,f"Wire transfer failed: rank {src} to rank {dst}")

    def prepare(self):
        self.sync_helpers()
        def cached(rank):
            def succeeds(*args):
                return subprocess.run(self.command(rank,self.helper(rank,*args)),
                                      stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
            if succeeds("check",rank):
                return True
            # A fresh checkout can rebuild its views entirely from cached rank
            # slices even when no node retains the original full expert layers.
            return succeeds("init",rank,"--offline") and succeeds("check",rank)
        ready=parallel(cached)
        if all(ready):
            print("All four existing rank views verified",flush=True)
            return
        if self.source is None:
            counts=parallel(lambda r:int(self.output(r,self.helper(r,"cached-layers"))))
            require(all(0<=x<=48 for x in counts),"Invalid cached-layer count")
            self.source=max(RANKS,key=lambda r:counts[r])
            print(f"Using rank {self.source} as source ({counts[self.source]}/48 full layers already cached)",flush=True)
        def common_misses(rank):
            return [] if ready[rank] else json.loads(self.output(rank,self.helper(rank,"missing-common")))
        misses=parallel(common_misses)
        def seed(src,dst,name):
            self.transfer(src,self.helper(src,"stream-common",name),dst,self.helper(dst,"receive-common",name))
        # A source with full experts can lack assets that another rank already owns.
        for name in misses[self.source]:
            donor=next((r for r in RANKS if name not in misses[r]),None)
            if donor is not None:
                seed(donor,self.source,name)
        args=["--offline"] if self.offline else []
        self.run(self.source,self.helper(self.source,"init",self.source,"--source",*args))
        for rank in RANKS:
            if rank==self.source or ready[rank]:continue
            # Shared cache mounts and independent downloads can satisfy a miss
            # during source setup. Recheck before sending multi-gigabyte files.
            for name in common_misses(rank):
                seed(self.source,rank,name)
            self.run(rank,self.helper(rank,"init",rank,"--offline"))
            missing=[int(i) for i in self.output(rank,self.helper(rank,"missing",rank)).split()]
            require(missing==sorted(set(missing)) and all(0<=i<48 for i in missing),"Unexpected missing-layer list")
            for layer in missing:
                self.transfer(self.source,self.helper(self.source,"stream",rank,layer),
                              rank,self.helper(rank,"receive",rank,layer))
        parallel(lambda r:self.run(r,self.helper(r,"check",r)))
        print("All four rank views verified",flush=True)

    def inspect(self,rank,kind,target):
        p=subprocess.run(self.command(rank,["docker",kind,"inspect",target]),capture_output=True,text=True)
        if p.returncode==0: return json.loads(p.stdout)[0]
        if p.returncode==1 and re.search(r"(?i)no such (?:object|container|image)",p.stderr):return None
        raise RuntimeError(f"Rank {rank} docker {kind} inspect failed: {p.stderr.strip()}")

    def images(self):
        primary=self.inspect(0,"image",IMAGE)
        require(primary,f"Build {IMAGE} on the head before starting")
        image=primary["Id"];labels=primary["Config"].get("Labels") or {}
        require(image_labels_match(labels),"Image source, rank-watch or stock NCCL differs from packaged recipe")
        # The immutable ID commits to the complete image rootfs. Validate its library without attaching a GPU.
        result=self.output(0,["docker","run","--rm","--runtime","runc","--network","none","--read-only",
                   "-e","NVIDIA_VISIBLE_DEVICES=void","--entrypoint","sha256sum",image,NCCL_LIB])
        require(result.split()==[NCCL_SHA,NCCL_LIB],"Stock NCCL runtime library checksum did not verify")
        for r in range(1,4):
            got=self.inspect(r,"image",IMAGE)
            if not got:
                print(f"Streaming runtime image to rank {r} over the wired ring",flush=True)
                self.transfer(0,["docker","image","save",IMAGE],r,["docker","image","load","--quiet"])
                got=self.inspect(r,"image",IMAGE)
            require(got and got["Id"]==image,f"Rank {r} has a different image under {IMAGE}; reconcile tags before launching")
        return image

    def owned(self,rank):
        obj=self.inspect(rank,"container",name(rank))
        if obj:
            labels=obj["Config"].get("Labels") or {}
            require(labels.get(OWNER)==RECIPE and labels.get(OWNER+".root")==self.root(rank) and
                    labels.get(OWNER+".rank")==str(rank),f"Refusing unrelated container using name {name(rank)} on rank {rank}")
        return obj

    @staticmethod
    def container_model(container):
        config=container["Config"]
        cmd=config.get("Cmd") or []
        require(cmd.count("--name")==1 and cmd.index("--name")+1<len(cmd),
                "Container is missing its served model ID")
        served=cmd[cmd.index("--name")+1]
        labels=config.get("Labels") or {}
        # The original launcher served only the normal checkpoint and did not label it.
        require(served in (*MODELS.values(),PREVIOUS_DERISKED_ID) and labels.get(OWNER+".model",MODELS["normal"])==served,
                f"Container model label and served ID disagree: {served}")
        return served

    def secret_paths(self, provision):
        def command(rank,action):
            return ["python3","-B","-c",SECRET_IO,action,self.root(rank)]
        def probe(rank):
            return json.loads(self.output(rank,command(rank,"probe")))
        records=parallel(probe)
        fingerprints={digest for _,digest in records if digest}
        require(len(fingerprints)<=1,"Rank secrets differ; reconcile the installation before starting")
        if any(digest is None for _,digest in records):
            require(provision,"A running rank's secret file is absent; inspect the installation")
            if fingerprints:
                owner=next(r for r in RANKS if records[r][1])
                key=self.run(owner,command(owner,"get"),stdout=subprocess.PIPE).stdout
                require(hashlib.sha256(key).hexdigest() in fingerprints,"Existing rank secret changed during setup")
            else:
                key=secrets.token_hex(32).encode("ascii")+b"\n"
            for r,(_,digest) in enumerate(records):
                if digest is None:self.run(r,command(r,"put"),input=key)
            records=parallel(probe)
            require(all(digest==hashlib.sha256(key).hexdigest() for _,digest in records),
                    "Incomplete rank-secret installation; retry before starting")
        require(all(Path(path).is_absolute() and "," not in path and "\n" not in path for path,_ in records),
                "Invalid private rank-secret path")
        return [path for path,_ in records]

    def status(self):
        states=parallel(self.owned)
        for r,x in enumerate(states):
            info=f"{x['State']['Status']} | {self.container_model(x)}" if x else "absent"
            print(f"Rank {r} ({self.ring.nodes[r]}): {info}")
        print(f"TP4 | context {CONTEXT} | one greedy thinking session | DSpark MTP 7 | BF16 KV")
        print(f"Head API: http://{self.ring.nodes[0]}:{PORT}/v1")
        if all(x and x["State"]["Running"] for x in states):
            models={self.container_model(x) for x in states}
            require(len(models)==1,"The running ranks report different model IDs")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=2) as reply: data=json.load(reply)
                require(data.get("model") in models,"Health endpoint reports another model")
                if data.get("status")=="ok" and data.get("warming") is False:
                    print("API: ready")
                else:
                    print("API: still loading or unhealthy")
            except (OSError,ValueError):
                print("API is still loading; inspect the rank logs")

    def wait_ready(self, expected_ids):
        model_id=MODELS[self.model]
        deadline=time.monotonic()+900
        print("Waiting for all four ranks and the model health check",flush=True)
        while time.monotonic()<deadline:
            states=parallel(self.owned)
            for rank,x in enumerate(states):
                require(x and x["Id"]==expected_ids[rank] and x["State"]["Status"]=="running",
                        f"Rank {rank} exited or changed while loading: {x['State'] if x else 'absent'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=3) as reply:
                    health=json.load(reply)
            except (OSError, ValueError):
                health={}
            require(health.get("model") in (None,model_id),"API port belongs to a different model")
            if health.get("status")=="ok" and health.get("warming") is False and health.get("model")==model_id:
                print(f"{model_id} is ready at http://{self.ring.nodes[0]}:{PORT}/v1",flush=True)
                print("TP4 | context 1048576 | one greedy thinking session | DSpark MTP 7 | BF16 KV")
                return
            time.sleep(3)
        raise RuntimeError("Model did not become healthy within 15 minutes")

    def stop(self, selected=None):
        states=parallel(self.owned)
        if selected:
            ids = {MODELS[selected],PREVIOUS_DERISKED_ID} if selected=="derisked" else {MODELS[selected]}
            require(all(self.container_model(x) in ids for x in states if x and x["State"]["Running"]),
                    f"A different model is running; use ./status.sh or omit --model to stop the active model")
        for r,x in enumerate(states):
            if x and x["State"]["Running"]:
                self.run(r,["docker","stop","-t","30",x["Id"]])

    def start(self):
        states=parallel(self.owned)
        for x in states:
            if x and x["State"]["Running"]:
                active=self.container_model(x)
                require(active==MODELS[self.model],
                        f"{active} is running; use ./stop.sh before starting {MODELS[self.model]}")
                labels=x["Config"].get("Labels") or {}
                if OWNER+".model" in labels:
                    require(labels.get(OWNER+".dense-sha256")==dense_sha256(self.model),
                            "Running model weights differ from the recipe; use ./stop.sh before starting the update")
        if all(x and x["State"]["Status"]=="running" for x in states):
            head_image=self.inspect(0,"image",IMAGE)
            require(head_image and all(x["Image"]==head_image["Id"] and image_labels_match(x["Config"].get("Labels")) for x in states),
                    f"Running ranks differ from the head's {IMAGE}; inspect status before stopping or replacing them")
            self.secret_paths(provision=False)
            self.wait_ready([x["Id"] for x in states])
            return
        require(all(not x or x["State"]["Status"] in ("created","exited") for x in states),
                "Partial or transitioning cluster; inspect status and stop the recipe before retrying")
        def preflight(r):
            self.run(r,["python3","-B","-c",PREFLIGHT,str(r)])
        parallel(preflight)
        self.fabric()
        image=self.images()
        self.prepare()
        parallel(preflight)
        private_paths=self.secret_paths(provision=True)
        attempt=uuid.uuid4().hex
        started_at=str(int(time.time()))
        launched={};reused=set()
        try:
            for r in RANKS:
                root=self.root(r)
                hub=self.output(r,self.helper(r,"cache-path"))
                require(Path(hub).is_absolute() and hub!="/" and "," not in hub and "\n" not in hub,"Invalid hub cache path")
                self.run(r,["mkdir","-p",root+"/runtime-cache"])
                cmd=docker_args(r,self.ring,root,hub,image,private_paths[r],self.model)
                digest=hashlib.sha256(json.dumps(cmd).encode()).hexdigest()
                x=states[r]
                if x and (x["Config"].get("Labels") or {}).get(OWNER+".command")==digest:
                    launched[r]=x["Id"];reused.add(r)
                else:
                    if x:self.run(r,["docker","rm",x["Id"]])
                    cmd[2:2]=["--label",OWNER+".command="+digest,"--label",OWNER+".attempt="+attempt]
                    launched[r]=self.output(r,cmd)
                require(re.fullmatch(r"[0-9a-f]{64}",launched[r]),"Docker returned an invalid container ID")
            for r in RANKS:
                self.run(r,["docker","start",launched[r]])
            self.wait_ready(launched)
        except BaseException:
            for r in RANKS:
                try:
                    x=self.owned(r)
                    if not x:continue
                    token=(x["Config"].get("Labels") or {}).get(OWNER+".attempt")
                    if token==attempt or (r in reused and x["Id"]==launched[r]):
                        if x["State"]["Status"]!="created":
                            try:
                                logs=subprocess.run(self.command(r,["docker","logs","--since",started_at,"--tail","24",x["Id"]]),
                                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=12)
                                if logs.returncode==0 and logs.stdout.strip():
                                    print(f"Rank {r} startup log:\n{logs.stdout[-6000:].rstrip()}",file=sys.stderr)
                            except (OSError,subprocess.TimeoutExpired):
                                pass
                        if x["State"]["Running"]:self.run(r,["docker","stop","-t","5",x["Id"]])
                        if token==attempt:self.run(r,["docker","rm",x["Id"]])
                except Exception as err:print(f"Rollback on rank {r}: {err}",file=sys.stderr)
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("start","stop","status","prepare","plan","distribute-image"))
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--plan",dest="start_action",action="store_const",const="plan",help="Show the launch plan")
    actions.add_argument("--prepare-only",dest="start_action",action="store_const",const="prepare",help="Prepare the selected weights")
    actions.add_argument("--distribute-image",dest="start_action",action="store_const",const="distribute-image",help="Distribute the runtime image")
    p.add_argument("--model",choices=tuple(MODELS),help="Select the checkpoint (default: normal)")
    p.add_argument("--ring-env",type=Path,default=Path(os.environ.get("INKLING_RING_ENV","~/llm/spark-vllm-docker/.env")).expanduser())
    p.add_argument("--source-rank",type=int,choices=RANKS,default=os.environ.get("INKLING_SOURCE_RANK"),
                   help="Prefer an explicit model source; default uses the fullest existing Hub cache, then the head")
    p.add_argument("--offline",action="store_true",help="Require all model downloads to be satisfied from existing caches")
    args=p.parse_args()
    if args.start_action:
        if args.action!="start":p.error("Start options apply only to start.sh")
        args.action=args.start_action
    if not args.ring_env.is_file():
        raise RuntimeError(f"Official ring configuration missing: {args.ring_env}. Pass --ring-env PATH or set INKLING_RING_ENV.")
    ring=Ring(ring_file(args.ring_env))
    cluster=Cluster(ring,args.source_rank,args.offline,args.model or "normal")
    if args.action=="plan":
        roots=[str(ROOT)]+[cluster.remote_dir]*3
        print(json.dumps({"model":MODELS[cluster.model],"head":ring.nodes[0],"nodes":ring.nodes,"api_port":PORT,
              "source_rank":cluster.source if cluster.source is not None else "automatic: fullest existing Hub cache, then head",
              "mtu":"read from official interfaces at startup","image":IMAGE,
              "rank_commands":[docker_args(r,ring,roots[r],"${HF_HUB_CACHE}",IMAGE,"<private rank-secret file>",cluster.model) for r in RANKS],
              "wired_paths_from_head":[[0],[0,1],[0,1,2],[0,3]]},indent=2))
        return
    if args.action=="status":cluster.status();return
    lock=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=="distribute-image":cluster.fabric();cluster.images()
        elif args.action=="prepare":
            cluster.fabric()
            cluster.prepare()
        elif args.action=="stop":cluster.stop(args.model)
        else:cluster.start()
    finally:
        os.close(lock)


if __name__=="__main__":
    try:main()
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(str(err))

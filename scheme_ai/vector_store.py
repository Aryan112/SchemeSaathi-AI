"""Small dense vector index: quantized MiniLM ONNX + normalized NumPy vectors.
No torch, Chroma, LangChain or Gemini API required for retrieval.
"""
import hashlib
import json
import os
import platform
import shutil
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np

from .catalog import catalog_hash, make_chunks

REPO="sentence-transformers/all-MiniLM-L6-v2"
REVISION="d83dd3760b5bfe921f2fe125446b17bf0b7eda8c"
VERSION="minilm-onnx-v1"
DIMENSION=384
MAX_LENGTH=256
VECTOR_DIR=Path(__file__).resolve().parents[1]/".runtime"
VARIANTS={
    "arm64":("model_qint8_arm64.onnx","4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"),
    "x86_64":("model_quint8_avx2.onnx","b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
}

class IndexNotReady(RuntimeError):
    pass

def variant():
    cpu=platform.machine().lower()
    cpu={"aarch64":"arm64","amd64":"x86_64"}.get(cpu,cpu)
    if cpu not in VARIANTS:
        raise RuntimeError("Unsupported CPU architecture for the deployment model: "+cpu)
    return VARIANTS[cpu]

def sha256_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def marker_path(records):
    return VECTOR_DIR/"manifest.json"

def ensure_assets():
    """Download only the two public artifacts pinned above. No inference API."""
    from huggingface_hub import hf_hub_download
    VECTOR_DIR.mkdir(parents=True,exist_ok=True)
    filename,expected=variant()
    model=VECTOR_DIR/"model.onnx"
    tokenizer=VECTOR_DIR/"tokenizer.json"
    if not model.is_file() or sha256_file(model)!=expected:
        print("Downloading quantized MiniLM model (about 23 MB)...",flush=True)
        downloaded=Path(hf_hub_download(repo_id=REPO,filename="onnx/"+filename,revision=REVISION,token=False))
        if sha256_file(downloaded)!=expected:
            raise RuntimeError("Model checksum mismatch. Refusing to run unverified weights.")
        tmp=model.with_suffix(".tmp")
        shutil.copyfile(downloaded,tmp)
        tmp.replace(model)
    # The tokenizer comes from the same immutable repository commit.
    source=Path(hf_hub_download(repo_id=REPO,filename="tokenizer.json",revision=REVISION,token=False))
    tmp=tokenizer.with_suffix(".tmp")
    shutil.copyfile(source,tmp)
    tmp.replace(tokenizer)
    return model,tokenizer

def pooled_vectors(hidden,mask):
    hidden=np.asarray(hidden,dtype=np.float32)
    mask=np.asarray(mask,dtype=np.float32)
    if hidden.ndim!=3 or hidden.shape[:2]!=mask.shape or hidden.shape[2]!=DIMENSION:
        raise RuntimeError("Unexpected embedding model output shape.")
    weights=mask[:,:,None]
    val=(hidden*weights).sum(axis=1)/np.maximum(weights.sum(axis=1),1e-9)
    norm=np.linalg.norm(val,axis=1,keepdims=True)
    if not np.isfinite(val).all() or np.any(norm<=1e-9):
        raise RuntimeError("Invalid embedding vector.")
    return np.asarray(val/norm,dtype=np.float32)

class Encoder:
    def __init__(self,model,tokenizer):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        self.tokenizer=Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        pad_id=self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:raise RuntimeError("Unexpected tokenizer: no padding token.")
        self.tokenizer.enable_padding(pad_id=pad_id,pad_token="[PAD]")
        options=ort.SessionOptions()
        options.intra_op_num_threads=1
        options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena=False
        options.enable_mem_pattern=False
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
        self.inputs={i.name:i.type for i in self.session.get_inputs()}
        allowed={"input_ids","attention_mask","token_type_ids"}
        if not {"input_ids","attention_mask"}<=self.inputs.keys() or not self.inputs.keys()<=allowed:
            raise RuntimeError("Unexpected ONNX input names.")
        outputs=self.session.get_outputs()
        token_outputs=[o.name for o in outputs if len(o.shape)==3]
        if not token_outputs:raise RuntimeError("Model does not produce token embeddings.")
        self.output=token_outputs[0]
    def encode(self,texts):
        if not texts:return np.empty((0,DIMENSION),dtype=np.float32)
        batches=[]
        for start in range(0,len(texts),8):
            tokens=self.tokenizer.encode_batch(texts[start:start+8])
            values={
                "input_ids":[t.ids for t in tokens],
                "attention_mask":[t.attention_mask for t in tokens],
                "token_type_ids":[t.type_ids for t in tokens],
            }
            feed={name:np.asarray(values[name],dtype=np.int32 if typ=="tensor(int32)" else np.int64)
                  for name,typ in self.inputs.items()}
            hidden=self.session.run([self.output],feed)[0]
            batches.append(pooled_vectors(hidden,feed["attention_mask"]))
        return np.concatenate(batches,axis=0)

def chunks_hash(chunks):
    return hashlib.sha256(json.dumps(chunks,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def expected_manifest(records,chunks):
    name,digest=variant()
    return {"version":VERSION,"catalog_hash":catalog_hash(records),
            "chunks_hash":chunks_hash(chunks),"record_count":len(records),
            "chunk_count":len(chunks),"dimension":DIMENSION,"model":REPO,
            "revision":REVISION,"model_file":name,"model_sha256":digest}

def build_index(records):
    chunks=list(make_chunks(records))
    if not chunks:raise RuntimeError("No searchable public records.")
    model,tokenizer=ensure_assets()
    marker=marker_path(records)
    marker.unlink(missing_ok=True)
    encoder=Encoder(model,tokenizer)
    matrix=[]
    for start in range(0,len(chunks),64):
        matrix.append(encoder.encode([entry[1] for entry in chunks[start:start+64]]))
        print(f"Embedded {min(start+64,len(chunks))}/{len(chunks)} chunks",flush=True)
    matrix=np.concatenate(matrix,axis=0)
    if matrix.shape!=(len(chunks),DIMENSION):
        raise RuntimeError("Incomplete embedding matrix.")
    tmp=VECTOR_DIR/"vectors.tmp"
    with tmp.open("wb") as f:np.save(f,matrix,allow_pickle=False)
    tmp.replace(VECTOR_DIR/"vectors.npy")
    manifest=expected_manifest(records,chunks)
    manifest.update(tokenizer_sha256=sha256_file(tokenizer),vector_sha256=sha256_file(VECTOR_DIR/"vectors.npy"))
    tmp=marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    tmp.replace(marker)
    return manifest

class DenseStore:
    def __init__(self,chunks,matrix,encoder):
        self.chunks=chunks
        self.matrix=matrix
        self.encoder=encoder
    def get(self,include=None):
        return {"ids":[c[0] for c in self.chunks]}
    def similarity_search(self,query,k,filter=None):
        if k<=0:return []
        q=self.encoder.encode([query])[0]
        scores=self.matrix@q
        selected=np.ones(len(self.chunks),dtype=bool)
        if filter is not None:
            selected=np.asarray([all(c[2].get(key)==val for key,val in filter.items()) for c in self.chunks])
        candidates=np.flatnonzero(selected)
        order=candidates[np.argsort(-scores[candidates],kind="stable")[:k]]
        return [SimpleNamespace(id=self.chunks[i][0],page_content=self.chunks[i][1],metadata=self.chunks[i][2])
                for i in order]

def open_index(records):
    chunks=list(make_chunks(records))
    try:
        marker=json.loads(marker_path(records).read_text(encoding="utf-8"))
        if any(marker.get(k)!=v for k,v in expected_manifest(records,chunks).items()):
            raise IndexNotReady("Catalog or embedding model changed; rebuild the index.")
        model=VECTOR_DIR/"model.onnx"
        tokenizer=VECTOR_DIR/"tokenizer.json"
        vectors=VECTOR_DIR/"vectors.npy"
        if (sha256_file(model)!=marker["model_sha256"] or
            sha256_file(tokenizer)!=marker["tokenizer_sha256"] or
            sha256_file(vectors)!=marker["vector_sha256"]):
            raise IndexNotReady("Index or model checksum mismatch.")
        matrix=np.load(vectors,allow_pickle=False)
        if matrix.shape!=(len(chunks),DIMENSION) or matrix.dtype!=np.float32 or not np.isfinite(matrix).all():
            raise IndexNotReady("Index vectors are unreadable.")
        if not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4):
            raise IndexNotReady("Index vectors are not normalized.")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise IndexNotReady("Build or refresh the deployment index: python -m scheme_ai.build_index") from exc
    return DenseStore(chunks,matrix,Encoder(model,tokenizer))

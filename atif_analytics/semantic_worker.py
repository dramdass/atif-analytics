"""Offline embedding subprocess. JSON lines in and scores out; no logs or network."""
import json,sys,os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from .semantic import TOPIC_ANCHORS,INTENT_ANCHORS

def _claim_protocol_stdout():
    sys.stdout.flush()
    proto_fd=os.dup(1)
    devnull_fd=os.open(os.devnull,os.O_WRONLY)
    try:
        os.dup2(devnull_fd,1)
    finally:
        os.close(devnull_fd)
    return os.fdopen(proto_fd,"w",encoding="utf-8")

def main():
    proto=_claim_protocol_stdout()
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer("BAAI/bge-small-en-v1.5",revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",local_files_only=True,trust_remote_code=False,device="mps" if torch.backends.mps.is_available() else "cpu")
        model.max_seq_length=160
        groups={}
        for name,anchors in (("topic",TOPIC_ANCHORS),("intent",INTENT_ANCHORS)):
            labels=list(anchors)
            vectors=model.encode([t for lab in labels for t in anchors[lab]],batch_size=64,normalize_embeddings=True,show_progress_bar=False)
            groups[name]=(labels,vectors.reshape(len(labels),-1,vectors.shape[-1]))
        proto.write(json.dumps({"ready":True},allow_nan=False)+"\n");proto.flush()
        for line in sys.stdin:
            req_id=None
            try:
                req=json.loads(line)
                if not isinstance(req,dict):
                    raise ValueError("invalid embedding request")
                req_id=req.get("req_id")
                if type(req_id) is not int or req_id<1:
                    raise ValueError("invalid req_id")
                texts=req.get("texts")
                if not isinstance(texts,list) or not all(isinstance(t,str) for t in texts):
                    raise ValueError("invalid embedding batch")
                vec=model.encode(texts,batch_size=48,normalize_embeddings=True,show_progress_bar=False)
                out=[{} for _ in texts]
                for name,(labels,a) in groups.items():
                    raw=np.einsum("nd,kad->nka",vec,a)
                    sims=np.sort(raw,axis=2)[:,:,-2:].mean(axis=2)
                    for i,ss in enumerate(sims):
                        order=np.argsort(ss)[::-1]
                        out[i][name]=[labels[order[0]],float(ss[order[0]]),float(ss[order[0]]-ss[order[1]])]
                proto.write(json.dumps({"req_id":req_id,"result":out},allow_nan=False)+"\n");proto.flush()
            except Exception:
                proto.write(json.dumps({"req_id":req_id,"error":"embedding failed"},allow_nan=False)+"\n");proto.flush()
    finally:
        proto.close()
if __name__=="__main__":main()

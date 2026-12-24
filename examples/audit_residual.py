"""Report exact agreement and abstention on a small, synthetic topic check."""
import argparse,json
from pathlib import Path
from atif_analytics.semantic import ResidualClient

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--python",required=True)
    p.add_argument("--model-path",required=True)
    args=p.parse_args()
    rows=json.loads(Path(__file__).with_name("synthetic-topic-audit.json").read_text())
    model=ResidualClient(args.python,args.model_path)
    try:predicted=model.classify([r["text"] for r in rows])
    finally:model.close()
    labeled=[(r["topic"],v) for r,v in zip(rows,predicted) if r["topic"]!="unknown"]
    accepted=[(truth,pred) for truth,pred in labeled if pred!="unknown"]
    correct=sum(truth==pred for truth,pred in accepted)
    print(json.dumps({"dataset":"synthetic-topic-audit","cases":len(rows),"substantive_or_coordination_cases":len(labeled),"accepted":len(accepted),"accepted_correct":correct,"accepted_incorrect":len(accepted)-correct,"abstained_on_labeled":len(labeled)-len(accepted),"correct_unknown":sum(r["topic"]==v=="unknown" for r,v in zip(rows,predicted))},indent=2))
if __name__=="__main__":main()

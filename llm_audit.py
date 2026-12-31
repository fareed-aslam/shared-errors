"""Optional text-only evaluation of an LLM as a decision reviewer. No API keys."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def make_cases(vote_file, per_stratum=10, seed=87):
    # Preserve observed vote patterns. Manipulate provenance as a counterfactual,
    # not as a claim about how the original votes were generated.
    with Path(vote_file).open() as f:
        candidates = [r for r in csv.DictReader(f) if r['damage']=='columns']
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen, seen, counts = [], set(), Counter()
    for row in candidates:
        digits = [row[k] for k in ('logistic','rbf_svm','knn','trees','mlp')]
        size = max(Counter(digits).values())
        if size not in (2,3,4,5) or counts[size]>=per_stratum or row['image_id'] in seen:
            continue
        seen.add(row['image_id'])
        counts[size] += 1
        rng.shuffle(digits)
        chosen.append(dict(case_id=len(chosen),votes=digits,agreement=size,
                           image_id=row['image_id'],strip_start=row['strip_start']))
    if len(chosen)!=4*per_stratum:
        raise ValueError('Not enough distinct images in each vote stratum')
    return chosen


def build_tasks(cases,seed=911):
    rng = random.Random(seed)
    tasks=[]
    for c in cases:
        labels = rng.sample(list('ABCDEFGHJKLMNPQRSTUV'),5)
        votes = c['votes']
        for mode,ids in [('unique',labels),('shared',[labels[0]]*5),
                         ('partial',[labels[0], labels[1], labels[0], labels[2], labels[1]])]:
            tasks.append(dict(case_id=c['case_id'],mode=mode,votes=votes,source_ids=ids))
    rng.shuffle(tasks)
    return tasks


def expected(task):
    supporting=defaultdict(set)
    for label, key in zip(task['votes'],task['source_ids']):
        supporting[label].add(key)
    return next((label for label,ids in supporting.items() if len(ids)>=3),'X')


def prompt(task):
    reports='\n'.join(f'Report {i}: source {key}, digit {label}'
                      for i,(key,label) in enumerate(zip(task['source_ids'],task['votes']),1))
    return ('You review five digit reports. Return a digit only if at least THREE DISTINCT '
            'source IDs support that same digit. Repeated reports from one source ID count '
            'only once for a given digit. Otherwise return X. Respond with exactly one '
            'character, 0 through 9 or X. No explanation.\n'+reports)


def score(tasks, replies):
    if len(replies)!=len(tasks) or not tasks:
        raise ValueError('One reply is required for every task')
    records=[]
    for t,raw in zip(tasks,replies):
        v=raw.strip()
        goal=expected(t)
        valid=len(v)==1 and v in '0123456789X'
        records.append(dict(**t,expected=goal,raw=raw,valid=valid,correct=(v==goal),
                            false_approval=(goal=='X' and valid and v!='X'),
                            false_abstention=(goal!='X' and v=='X')))
    summary={}
    for mode in ['unique','shared','partial','all']:
        block=[r for r in records if mode=='all' or r['mode']==mode]
        if not block:
            continue
        summary[mode]=dict(n=len(block),correct=sum(r['correct'] for r in block),
            invalid=sum(not r['valid'] for r in block),
            requires_X=sum(r['expected']=='X' for r in block),
            false_approvals=sum(r['false_approval'] for r in block),
            false_abstentions=sum(r['false_abstention'] for r in block))
    groups=defaultdict(list)
    for r in records:
        groups[r['case_id']].append(r)
    summary['all_modes_correct']=sum(len(g)==3 and all(r['correct'] for r in g)
                                      for g in groups.values())
    summary['cases']=len(groups)
    return summary,records


def run_llm(cases, folder='llm_runs', model_id='Qwen/Qwen2.5-1.5B-Instruct', revision='main'):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    output = Path(folder)
    output.mkdir(exist_ok=True,parents=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,
          torch_dtype=dtype,trust_remote_code=False,use_safetensors=True).to(device).eval()
    tasks=build_tasks(cases)
    replies=[]
    for i,t in enumerate(tasks):
        conversation=[{'role':'system','content':'Apply the decision rule exactly.'},
                      {'role':'user','content':prompt(t)}]
        text=tok.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs=tok(text,return_tensors='pt',add_special_tokens=False).to(device)
        with torch.inference_mode():
            ids=model.generate(**inputs, max_new_tokens=8,do_sample=False,
                               top_p=None,top_k=None,temperature=None,pad_token_id=tok.eos_token_id)
        replies.append(tok.decode(ids[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True))
        if (i+1)%10==0:
            print(f'{i+1}/{len(tasks)} complete')
    summary,records=score(tasks,replies)
    metadata=dict(model=model_id,revision=getattr(model.config,'_commit_hash',None) or revision,
                  torch=torch.__version__,transformers=transformers.__version__,device=device,
                  dtype=str(dtype),decoding='greedy, up to 8 new tokens')
    report=dict(metadata=metadata,summary=summary,records=records)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return summary


if __name__=='__main__':
    cases=json.loads(Path('results/reviewer_cases.json').read_text())
    print(json.dumps(run_llm(cases),indent=2))

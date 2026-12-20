#!/usr/bin/env python3
"""Track C M3 hardware gate; run on an idle Apple Silicon machine with the local checkpoints."""
import argparse
import array
import http.client
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
PROMPTS = json.loads((RESULTS / 'track_a_prompt_token_ids.json').read_text())['token_ids']
CLI = Path(os.environ.get('GLIMMER_CLI', ROOT / 'build/glimmer15_cli'))
SERVER = Path(os.environ.get('GLIMMER_SERVER', ROOT / 'build/glimmer15_server'))
MODEL = os.environ.get('GLIMMER_MODEL', str(Path.home() / 'Models/muse-glimmer-1.5-int4'))
ASSISTANT = os.environ.get('GLIMMER_ASSISTANT', str(Path.home() / 'Models/muse-glimmer-1.5-int4-assistant'))
SECTIONS = ('parity', 'prefix_small', 'prefix4k', 'prefix16k', 'long32k', 'adaptive', 'http')


def csv(tokens):
    return ','.join(map(str, tokens))


def cli(tokens, *options, max_tokens=65, ctx=8192, mode='q4_qat', k='7', ignore_eos=True):
    cmd = [str(CLI), '--model', MODEL, '--assistant', ASSISTANT,
           '--ctx', str(ctx), '--kv-mode', mode, '--spec-mode', 'dflash', '--draft-k', k,
           '--warmup-tokens', csv(PROMPTS['warmup']), '--tokens', csv(tokens), '--max-tokens', str(max_tokens)]
    if ignore_eos:
        cmd.append('--ignore-eos')
    begin = time.monotonic()
    run = subprocess.run(cmd + [str(x) for x in options], cwd=ROOT, text=True, capture_output=True, timeout=3600)
    if run.returncode:
        raise RuntimeError(f'CLI exited {run.returncode}: {run.stderr[-4000:]}')
    result = json.loads(run.stdout)
    result['process_wall_s'] = time.monotonic() - begin
    if run.stderr:
        result['stderr'] = run.stderr
    return result


def floats(path):
    out = array.array('f')
    out.frombytes(path.read_bytes())
    return out


def parity(tmp):
    rows, checks = {}, {}
    for key in ('code_review_1k', 'repo_context_4k'):
        arms = {mode: cli(PROMPTS[key], '--dump-logits', tmp / mode, mode=mode) for mode in ('fp16', 'q4_qat')}
        p, q = (floats(tmp / m / 'final_logits.f32') for m in arms)
        assert len(p) == len(q) == 202048
        cosine = math.fsum(a*b for a, b in zip(p, q)) / math.sqrt(math.fsum(x*x for x in p)*math.fsum(x*x for x in q))
        fp, qat = arms.values()
        greedy = next((i for i, (a, b) in enumerate(zip(fp['generated_ids'], qat['generated_ids'])) if a != b), len(qat['generated_ids']))
        memory_ratio = fp['global_kv_mib']/qat['global_kv_mib']
        rate_ratio = qat['decode_tok_s']/fp['decode_tok_s']
        rows[key] = dict(logit_cosine=cosine, exact_greedy_prefix=greedy, global_kv_reduction=memory_ratio,
                         decode_rate_ratio=rate_ratio, runs=arms)
        checks[f'{key}_logits'] = cosine >= .999
        checks[f'{key}_greedy'] = greedy == len(fp['generated_ids']) == len(qat['generated_ids'])
        checks[f'{key}_allocation'] = abs(memory_ratio-3.2)<1e-5
        checks[f'{key}_no_decode_slowdown'] = rate_ratio >= 1
    return rows, checks


def restart(n, tmp):
    seed = PROMPTS['repo_context_4k']
    tokens = (seed*((n+4095)//4096))[:n]
    delta = PROMPTS['python_intervals'][:64]
    ctx = 32768 if n > 4096 else 8192
    directory = tmp / 'ssd'
    flags = ('--prefix-cache-dir', directory)
    save = cli(tokens, *flags, ctx=ctx, max_tokens=0)
    snapshot, = directory.glob('*.glpc')
    with snapshot.open('rb') as f:
        assert f.read(8) == b'GLPC0001'
    file_bytes = snapshot.stat().st_size
    # Separate subprocesses; warm model weights with an unrelated prompt before timing TTFT.
    warm = cli(tokens+delta, *flags, '--kv-state-digest', ctx=ctx, max_tokens=64)
    cold = cli(tokens+delta, '--kv-state-digest', ctx=ctx, max_tokens=64)
    speedup = cold['ttft_s']/warm['ttft_s']
    checks = dict(restarted_ssd=warm['prefix_source']=='ssd' and warm['prefix_tokens']==n,
                  exact_tokens=warm['generated_ids']==cold['generated_ids'] and len(cold['generated_ids'])==64,
                  byte_exact_state=warm['kv_state_digest']==cold['kv_state_digest'] and bool(cold['kv_state_digest']),
                  restore_under_500ms=0 < warm['restore_ms'] < 500,
                  ttft_speedup=speedup >= (50 if n > 4096 else 10),
                  zero_incremental_swap=all(row['swap_delta_mib'] <= 0 for row in (save,warm,cold)))
    return dict(n=n, delta=len(delta), file_bytes=file_bytes, ttft_speedup=speedup, save=save, warm=warm, cold=cold), checks


def prefix_audit(tmp):
    n=257 # split inside an M=32 prompt tile rather than on a natural boundary
    tokens=PROMPTS['repo_context_4k'][:n]
    full=tokens+PROMPTS['python_intervals'][:19]
    flags=('--prefix-cache-dir', tmp)
    save=cli(tokens,*flags,max_tokens=0)
    original,=tmp.glob('*.glpc')
    warm=cli(full,*flags,'--kv-state-digest',max_tokens=9)
    cold=cli(full,'--kv-state-digest',max_tokens=9)
    longest=cli(full,*flags,'--kv-state-digest',max_tokens=9)
    for p in tmp.glob('*.glpc'):
        if p!=original:
            p.unlink()
    with original.open('r+b') as f:
        f.seek(-1,os.SEEK_END)
        last=f.read(1)
        f.seek(-1,os.SEEK_END)
        f.write(bytes([last[0]^0xff]))
    corrupt=cli(full,*flags,'--kv-state-digest',max_tokens=9)
    checks=dict(unaligned_ssd=warm['prefix_source']=='ssd' and warm['prefix_tokens']==n,
                unaligned_state=warm['kv_state_digest']==cold['kv_state_digest'],
                unaligned_tokens=warm['generated_ids']==cold['generated_ids'],
                longest_exact_prefix=longest['prefix_tokens']==len(full) and longest['prefix_source']=='ssd'
                    and longest['kv_state_digest']==cold['kv_state_digest'],
                corruption_rejected=corrupt['prefix_source']=='miss' and 'checksum mismatch' in corrupt.get('stderr','')
                    and corrupt['kv_state_digest']==cold['kv_state_digest'])
    return dict(save=save,warm=warm,cold=cold,longest=longest,corrupt=corrupt),checks


def long_session(log):
    tokens = (PROMPTS['repo_context_4k']*8)[:32704]
    if log:
        # Import a run started separately with identical fixture, warmup and options.
        rows = log.read_text().splitlines()
        run = json.loads(next(line for line in rows if line.startswith('{')))
    else:
        run = cli(tokens, ctx=32768, max_tokens=65)
    return run, dict(reached_32k=run['prompt_tokens']+run['decode_steps']==32768 and run['global_kv_mib']==130,
                     warm_decode=run['decode_steps']==64 and run['decode_tok_s']>0,
                     zero_incremental_swap=run['swap_delta_mib']<=0)


def adaptive(fixed=None):
    runs = {'7': fixed or {}, 'adaptive': {}}
    for name, tokens in PROMPTS.items():
        if name == 'warmup':
            continue
        for k in runs:
            if name not in runs[k]:
                runs[k][name] = cli(tokens, k=k, mode='fp16', max_tokens=256, ignore_eos=False)
                print(f"  {k} {name}: {runs[k][name]['decode_tok_s']:.2f} tok/s",flush=True)
    mixed = {k: 1000*sum(r['decode_steps'] for r in v.values())/sum(r['decode_ms'] for r in v.values()) for k,v in runs.items()}
    tool = runs['adaptive']['json_tool_call']['decode_tok_s']
    return dict(mixed=mixed, runs=runs, reused_fixed=bool(fixed)), dict(mixed_at_least_27=mixed['adaptive']>=27,
        matches_fixed_k7=mixed['adaptive']>=mixed['7'], tool_at_least_44=tool>=44,
        coding_matches_k7=all(runs['adaptive'][name]['decode_tok_s']>=.97*runs['7'][name]['decode_tok_s']
                              for name in ('code_review_1k','python_intervals')),
        zero_incremental_swap=all(r['swap_delta_mib']<=0 for a in runs.values() for r in a.values()))


def http_test(tmp):
    # Deliberately validate the actual model response, not a mock tool-parser response.
    tool = {'type':'function','function':{'name':'currency.quote','description':'Look up a currency conversion quote',
            'parameters':{'type':'object','required':['base','quote','amount'],
              'properties':{'base':{'type':'string'},'quote':{'type':'string'},'amount':{'type':'number'}}}}}
    port=18091
    def request(path, data=None, headers=None):
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=120)
        begin=time.monotonic()
        try:
            c.request('POST' if data is not None else 'GET',path,json.dumps(data) if data is not None else None,
                      {'Content-Type':'application/json', **(headers or {})})
            r=c.getresponse()
            if r.status!=200:
                raise RuntimeError(f'{path} HTTP {r.status} {r.read().decode()}')
            if data is not None and data.get('stream'):
                assert r.getheader('Content-Type')=='text/event-stream'
                frames=[]
                done=False
                first_body=None
                for line in r:
                    if line==b'data: [DONE]\n':
                        done=True
                    elif line.startswith(b'data: '):
                        frame=json.loads(line[6:])
                        if 'error' in frame:
                            raise RuntimeError(frame['error'])
                        for choice in frame['choices']:
                            if first_body is None and (choice.get('text') or any(choice.get('delta', {}).get(k) for k in ('reasoning_content','content','tool_calls'))):
                                first_body=time.monotonic()-begin
                        frames.append(frame)
                assert done and frames
                return frames, first_body
            return json.loads(r.read()) if path!='/metrics' else dict((k,float(v)) for k,v in (line.split() for line in r.read().decode().splitlines()))
        finally:
            c.close()
    reject = subprocess.run([str(SERVER),'--host','0.0.0.0'],capture_output=True,timeout=10).returncode != 0
    path='/v1/chat/completions'
    log=tmp/'server.log'
    with log.open('w') as err:
        proc=subprocess.Popen([str(SERVER),'--host','127.0.0.1','--port',str(port),'--ctx','8192',
             '--model',MODEL,'--assistant',ASSISTANT,'--prefix-cache-dir',str(tmp/'server-cache'),
             '--prefix-min-tokens','128'],cwd=ROOT,stderr=err)
        try:
            deadline=time.monotonic()+120
            while True:
                try:
                    health=request('/health'); break
                except OSError:
                    if proc.poll() is not None or time.monotonic()>=deadline:
                        raise RuntimeError(log.read_text())
                    time.sleep(.1)
            models=request('/v1/models')
            chats={}
            for effort in ('low','high'):
                payload={'messages':[{'role':'user','content':'Say only the word blue, with no punctuation.'}],
                         'reasoning_effort':effort,'max_tokens':512 if effort=='high' else 96,'temperature':0}
                one=request(path,payload)
                assistant=one['choices'][0]['message']
                follow={'role':'user','content':'Now say only the word green.'}
                frames, ttft=request(path,{**payload,'messages':payload['messages']+[assistant,follow],
                                           'stream':True,'stream_options':{'include_usage':True}})
                content=''.join(c.get('delta',{}).get('content','') for f in frames for c in f['choices'])
                reasoning=''.join(c.get('delta',{}).get('reasoning_content','') for f in frames for c in f['choices'])
                chats[effort]=dict(one=one,two_content=content,two_reasoning=reasoning,two_ttft_s=ttft,
                                   usage=frames[-1]['usage'],metrics=request('/metrics'))
            # Unrelated cold request drops live state; reusing the original high-effort prompt must restore RAM.
            _=request('/v1/completions',{'prompt':'The sky is','max_tokens':2,'cache_prompt':False,'top_k':1,'top_p':.9,'temperature':.2})
            restores=request('/metrics')['glimmer_prefix_cache_restores_total']
            ram=request(path,{**payload, 'max_tokens':1})
            ram_hit=request('/metrics')['glimmer_prefix_cache_restores_total']>restores
            no_cache=request(path,{**payload,'max_tokens':1},{'X-Glimmer-Cache':'off'})
            payload={'messages':[{'role':'user','content':'Call the supplied currency tool to quote 175 USD in JPY. Use the tool schema; do not answer in prose.'}],
                     'tools':[tool],'reasoning_effort':'low','max_tokens':192,'temperature':0}
            tool_result=request(path,payload)
            tool_frames,_=request(path,{**payload,'stream':True,'stream_options':{'include_usage':True}})
            def typed(calls):
                return any(c['function']['name']=='currency.quote' and type(a.get('amount')) in (int,float)
                           and a['amount']==175 and a.get('base')=='USD' and a.get('quote')=='JPY'
                           for c in calls for a in [json.loads(c['function']['arguments'])])
            blocking=tool_result['choices'][0]['message'].get('tool_calls',[])
            streamed=[t for f in tool_frames for c in f['choices'] for t in c.get('delta',{}).get('tool_calls',[])]
            metrics=request('/metrics')
            checks=dict(loopback_only=reject, health=health['status']=='ok' and health['kv_mode']=='q4_qat',
                models=models['data'][0]['id']==health['model'], metrics=all(f'glimmer_{k}' in metrics for k in ('rss_mib','decode_tok_s','tau_draft','S_0','S_15')),
                ram_restore=ram_hit and ram['usage']['prompt_tokens_details']['cached_tokens']>0,
                cache_off=no_cache['usage']['prompt_tokens_details']['cached_tokens']==0,
                tool_schema=typed(blocking), stream_tool_schema=typed(streamed))
            for effort,r in chats.items():
                checks[f'{effort}_warm_turn2']=r['two_ttft_s'] is not None and r['two_ttft_s']<1 and r['usage']['prompt_tokens_details']['cached_tokens']>0
                message=r['one']['choices'][0]['message']
                checks[f'{effort}_content']=message['content']=='blue' and r['two_content']=='green'
                checks[f'{effort}_reasoning']=bool(message.get('reasoning_content')) and bool(r['two_reasoning'])
            return dict(health=health, models=models, chats=chats, ram=ram['usage'], tool=tool_result, streamed_tools=streamed, metrics=metrics), checks
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()


def report(data):
    data['pass'] = len(data['sections'])==len(SECTIONS) and all(s['checks'] and all(s['checks'].values()) for s in data['sections'].values())
    (RESULTS/'m3_gate.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    out = ['# Track C Milestone 3 hardware gate', '', f"{data['device']}, macOS {data['os']}: **{'PASS' if data['pass'] else 'NOT PASSED'}**", '',
           '| Section | Check | Result |','|---|---|---|']
    for name in SECTIONS:
        s=data['sections'].get(name)
        if s is None:
            out.append(f'| {name} | not measured | — |')
        elif 'error' in s:
            out.append(f"| {name} | {s['error'].splitlines()[0].replace('|','/')} | ERROR |")
        else:
            out.extend(f"| {name} | {c} | {'PASS' if v else 'FAIL'} |" for c,v in s['checks'].items())
    out += ['','## Measurements','']
    for name,s in data['sections'].items():
        if 'rows' not in s:
            continue
        r=s['rows']
        if name=='parity':
            for prompt,a in r.items():
                fp,q=a['runs'].values()
                out.append(f"- {prompt}: cosine **{a['logit_cosine']:.8f}**, exact greedy prefix **{a['exact_greedy_prefix']}/65**, "
                           f"global KV {fp['global_kv_mib']:.2f} → {q['global_kv_mib']:.2f} MiB, decode {fp['decode_tok_s']:.2f} → {q['decode_tok_s']:.2f} tok/s.")
        elif name in ('prefix4k','prefix16k'):
            out.append(f"- {name}: cold {r['cold']['ttft_s']:.3f} s → warm {r['warm']['ttft_s']:.3f} s ({r['ttft_speedup']:.1f}×); "
                       f"restore {r['warm']['restore_ms']:.1f} ms, file {r['file_bytes']/2**20:.2f} MiB.")
        elif name=='long32k':
            out.append(f"- 32K: prefill {r['ttft_s']:.2f} s, final 64 decode steps {r['decode_tok_s']:.2f} tok/s, "
                       f"RSS {r['rss_mib']:.2f} MiB, Metal {r['metal_allocated_mib']:.2f} MiB, swap Δ {r['swap_delta_mib']:.2f} MiB.")
        elif name=='adaptive':
            out.append(f"- FP16 K7 / adaptive mixed {r['mixed']['7']:.2f} / {r['mixed']['adaptive']:.2f} tok/s; "
                       f"adaptive tool {r['runs']['adaptive']['json_tool_call']['decode_tok_s']:.2f} tok/s."
                       + (' Fixed K7 was reused from the first sweep on this host.' if r.get('reused_fixed') else ''))
        elif name=='http':
            for effort,row in r['chats'].items():
                ttft='not emitted' if row['two_ttft_s'] is None else f"{row['two_ttft_s']:.3f} s"
                out.append(f"- HTTP {effort}: Turn 2 first text/reasoning {ttft}, cached "
                           f"{row['usage']['prompt_tokens_details']['cached_tokens']} tokens.")
    out += ['', 'TTFT for CLI runs excludes engine construction and a separate warm-up prompt. SSD restart refers to a new process; OS page cache is not purged. HTTP TTFT measures the first reasoning/content/tool delta, not the role frame.']
    if 'regressions' in data:
        out += ['', '## Regression runs', '']
        out.extend(f'- `{name}`: {status}' for name,status in data['regressions'].items())
    (RESULTS/'m3_gate.md').write_text('\n'.join(out)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',choices=SECTIONS,nargs='+')
    p.add_argument('--reuse-long-log',type=Path)
    p.add_argument('--reuse-fixed',action='store_true',help='reuse the prior fixed K7 arm for a scheduler-only retest')
    p.add_argument('--resume',action='store_true',help='keep existing rows for sections not selected with --only')
    a=p.parse_args()
    data=json.loads((RESULTS/'m3_gate.json').read_text()) if a.resume else dict(
        device=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
        os=platform.mac_ver()[0],sections={})
    for name in a.only or SECTIONS:
        print(f'M3: {name}',flush=True)
        with tempfile.TemporaryDirectory(prefix='glimmer-m3-') as d:
            try:
                tmp=Path(d)
                if name=='parity': result=parity(tmp)
                elif name=='prefix_small': result=prefix_audit(tmp)
                elif name.startswith('prefix'): result=restart(4096 if name=='prefix4k' else 16384,tmp)
                elif name=='long32k': result=long_session(a.reuse_long_log)
                elif name=='adaptive':
                    fixed=data['sections']['adaptive']['rows']['runs']['7'] if a.reuse_fixed else None
                    result=adaptive(fixed)
                else: result=http_test(tmp)
                rows,checks=result
                data['sections'][name]=dict(rows=rows,checks=checks)
                print(json.dumps(checks),flush=True)
            except Exception as e:
                data['sections'][name]=dict(error=f'{type(e).__name__}: {e}',checks={})
                print(data['sections'][name]['error'],flush=True)
            report(data)
    return 0 if all(data['sections'][k]['checks'] and all(data['sections'][k]['checks'].values()) for k in (a.only or SECTIONS)) else 1


if __name__=='__main__':
    raise SystemExit(main())
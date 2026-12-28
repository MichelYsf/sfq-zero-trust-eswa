"""Optional provenance check. Pass the root of an LF checkout of the cited commit."""
from pathlib import Path
import hashlib
import json
import sys
import yaml

if not __debug__:
    raise SystemExit("Use normal Python execution without -O")
root = Path(sys.argv[1])
d = json.loads(Path(__file__).with_name("design.json").read_text())
files = {
    'src/policy_definitions.yaml':'ee197e1ba03b31d2330822095ef45a84d5bc8fb9',
    'data/simulation_parameters.yaml':'57955e7645b8b542732df7f91f246c5d52ce729e',
    'src/sfq_calculator.py':'10d0802616ee02272bb29e2dcc573ce2e7a7a2b3',
    'src/monte_carlo_sim.py':'1f5b961a0111a018488ca58e8598156d04f8e18d'
}
for name, expected in files.items():
    data = (root/name).read_bytes()
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==expected, name
policies, original = [yaml.safe_load((root/name).read_text(encoding='utf8')) for name in list(files)[:2]]
cols=['latency','failure_rate','prompts_per_user','helpdesk_per_100_users']
base=original['baseline']
assert base['latency_distribution']['mu']==-0.2
assert d['baseline']==[820]+[round(base[c]*z) for c,z in zip(cols[1:],[10000,100,10])]
assert d['bounds']==[[round(x*z) for x in original['clamping'][c]]
                     for c,z in zip(cols,[1000,10000,100,10])]
assert [original['noise'][c] for c in cols]==[.05,.1,.05,.1]
assert [original['component_weights']['helpdesk' if k=='support' else k] for k in d['criterion_order']]==[v/100 for v in d['criterion_percent']]
assert [original['scenario_weights'][s] for s in d['scenario_order']]==[v/100 for v in d['scenario_percent']]
keys=['baseline_password_only','risk_based_mfa','device_compliance','phishing_resistant_mfa','combined_controls']
for p,key in zip(d['policies'],keys,strict=True):
    old=policies[key]
    # 100 bp per percentage point is an explicit convention for the new analysis.
    assert [old['deltas'][c] for c in cols]==[v/z for v,z in zip(p['add'],[1000,100,100,10])]
    assert [old['residual_effectiveness'][s] for s in d['scenario_order']]==[v/100 for v in p['mitigation_percent']]
print("PASS  Four historical Git blobs and mapping of public defaults to study inputs")

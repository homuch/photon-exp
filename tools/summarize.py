import json, sys
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    comp = [r for r in rows if r["chunks"] > 0]
    print(f"== {path.split('/')[-1]}: cases={len(rows)} baseline_exact={sum(r['baseline_exact'] for r in rows)} "
          f"hiergen_exact={sum(r['hiergen_exact'] for r in rows)} | compressed={len(comp)} exact={sum(r['hiergen_exact'] for r in comp)}")
    for r in comp:
        print("   tok=", r["prompt_tokens"], "exp=", r["expected"], "hier=", repr(r["hiergen"][:20]))

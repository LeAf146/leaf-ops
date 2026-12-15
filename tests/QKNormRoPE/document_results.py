"""Refresh existing stage timing sections without replacing prose or README."""
from pathlib import Path
import json,re
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'QKNormRoPE'
RESULTS=TEST_ROOT/'results'
def main():
    timings=json.loads((RESULTS/'timings.json').read_text())
    count=0
    for folder in sorted(ROOT.glob('step*')):
        path=folder/'ANALYSIS.md'
        if not path.is_file():continue
        rows=[r for r in timings if r['stage']==folder.name and r['dtype']=='torch.bfloat16']
        if not rows:continue
        title='## BF16 Hq32/Hk8/d128实测'
        text=path.read_text(encoding='utf-8')
        if title not in text:continue
        section=title+'\n\n| T | 本步ms | 五kernel ms | 加速比 |\n|---|---|---|---|\n'
        for r in rows:
            base=next(b for b in timings if b['stage']=='step0_split_five' and b['dtype']==r['dtype'] and b['m']==r['m'])
            section+=f"| {r['m']} | {r['median_ms']:.6f} | {base['median_ms']:.6f} | {base['median_ms']/r['median_ms']:.3f}x |\n"
        text=re.sub(re.escape(title)+r'\n\n\|[^\n]*\n(?:\|[^\n]*\n)*',lambda _:section,text,count=1)
        path.write_text(text,encoding='utf-8',newline='\n');count+=1
    print('QKR_TIMING_SECTIONS',count)
if __name__=='__main__':main()

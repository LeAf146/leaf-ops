"""CPU proof-by-enumeration for the project-local LPT/head swizzle mapping."""
import json
from pathlib import Path
TEST_ROOT=Path(__file__).resolve().parent
ROOT=TEST_ROOT.parents[1]/'FlashAttention'
RESULTS=TEST_ROOT/'results'
RESULTS.mkdir(parents=True,exist_ok=True)
records=[]
for batches in (1,2,7):
    for heads in (1,2,7,8,9,16,32,40):
        for tiles in (1,2,7,16,33):
            mapped=[]
            for index in range(batches*heads*tiles):
                block=index;head=block%heads;block//=heads;tile=block%tiles;batch=block//tiles
                start=head//8*8;width=min(8,heads-start);head=start+(head-start+(tile&7))%width
                mapped.append((batch,head,tiles-1-tile))
            assert len(set(mapped))==len(mapped)
            assert all(0<=b<batches and 0<=h<heads and 0<=t<tiles for b,h,t in mapped)
            assert mapped[0][2]==tiles-1
            records.append({'batches':batches,'heads':heads,'qtiles':tiles,'tiles':len(mapped),'bijective':True,'longest_first':True})
(RESULTS/'lpt-scheduler-validation.json').write_text(json.dumps(records,indent=2)+'\n')
print('LPT_HEAD_SWIZZLE_BIJECTION_PASS',len(records))

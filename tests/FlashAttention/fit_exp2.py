# 用线性规划拟合 exp2 三次多项式，并保存系数及密集采样相对误差。
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
root=Path(__file__).resolve().parent
RESULTS=root/'results'
RESULTS.mkdir(parents=True,exist_ok=True)
x=np.linspace(-.5,.5,20001);y=np.exp2(x);basis=np.stack((np.ones_like(x),x,x*x,x*x*x),axis=1)
rows=np.concatenate((np.c_[basis,-y],np.c_[-basis,-y]));rhs=np.r_[y,-y]
fit=linprog([0,0,0,0,1],A_ub=rows,b_ub=rhs,bounds=[(None,None)]*4+[(0,None)],method='highs')
assert fit.success,fit.message
c=fit.x[:4];dense=np.linspace(-.5,.5,1000001);p=sum(c[i]*dense**i for i in range(4));error=float(np.max(np.abs(p/np.exp2(dense)-1)))
result={'coefficients_constant_to_cubic':c.tolist(),'sampled_relative_bound':error,'linear_program_bound':float(fit.x[4]),'interval':[-.5,.5],'scipy_method':'highs','grid_points':20001,'validation_points':1000001}
(RESULTS/'exp2-fit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
